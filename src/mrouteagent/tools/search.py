"""Search tools: glob finds files by name; grep searches file contents.

glob is pure Python, skipping VCS and dependency directories. grep prefers `rg`
(ripgrep) when installed so .gitignore and binary files are handled natively,
and falls back to pure-Python regex scanning otherwise, always bounding match
count, line length, and total output bytes.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from .base import Tool, ToolContext, ToolError
from .fs import resolve_path

SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache",
    ".pytest_cache", ".gradle", ".idea", ".next", ".nuxt", "Pods", "DerivedData", ".dart_tool",
}
MAX_BYTES = 50 * 1024
GREP_MAX_BYTES = 25 * 1024
GREP_MAX_LINE_CHARS = 400
GREP_DEFAULT_LIMIT = 100
GREP_MAX_LIMIT = 200
GREP_MAX_FILE_BYTES = 2 * 1024 * 1024
TIME_BUDGET_S = 30.0
GLOB_LIMIT = 1000


def glob_to_regex(pattern: str) -> re.Pattern:
    """Translate a glob into a regex over a /-separated relative path.
    `**` crosses directories, `*` and `?` do not. A pattern without `/`
    matches the file name at any depth."""
    pattern = pattern.replace("\\", "/").lstrip("/")
    if "/" not in pattern:
        pattern = "**/" + pattern
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "{" and "}" in pattern[i:]:
            end = pattern.index("}", i)
            out.append("(?:" + "|".join(re.escape(x) for x in pattern[i + 1:end].split(",")) + ")")
            i = end + 1
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("".join(out) + r"\Z", re.IGNORECASE if os.name == "nt" else 0)


def walk(root: Path, deadline: float):
    """Yield (relative posix path, absolute path) of files under root, skipping
    SKIP_DIRS. Stops quietly at the deadline; the caller reports it."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        if time.monotonic() > deadline:
            return
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        for name in sorted(filenames):
            rel = name if rel_dir == "." else f"{rel_dir}/{name}"
            yield rel, os.path.join(dirpath, name)


def _root(ctx: ToolContext, path: str | None) -> Path:
    root = resolve_path(ctx.cwd, path or ".")
    if not root.exists():
        raise ToolError(f"Path not found: {root}")
    return root


# -- glob --------------------------------------------------------------------
def _glob(root: Path, pattern: str, limit: int) -> str:
    if not root.is_dir():
        raise ToolError(f"{root} is not a directory.")
    regex = glob_to_regex(pattern)
    deadline = time.monotonic() + TIME_BUDGET_S
    found = []
    for rel, full in walk(root, deadline):
        if regex.match(rel):
            try:
                found.append((os.path.getmtime(full), rel))
            except OSError:
                pass
    timed_out = time.monotonic() > deadline
    if not found:
        return "No files found." + (" (search stopped after 30 seconds; narrow the path)" if timed_out else "")
    found.sort(reverse=True)  # most recently modified first
    shown = [rel for _, rel in found[:limit]]
    out = "\n".join(shown)
    notes = []
    if len(found) > limit:
        notes.append(f"showing {limit} of {len(found)} files; use a narrower pattern or path")
    if timed_out:
        notes.append("search stopped after 30 seconds; results may be incomplete")
    return out + (f"\n\n[{'; '.join(notes).capitalize()}.]" if notes else "")


async def glob(args: dict, ctx: ToolContext) -> str:
    limit = max(1, min(int(args.get("limit") or GLOB_LIMIT), GLOB_LIMIT))
    return await asyncio.to_thread(_glob, _root(ctx, args.get("path")), args["pattern"], limit)


# -- grep --------------------------------------------------------------------
def _clip_line(text: str) -> str:
    text = text.rstrip("\r\n")
    if len(text) > GREP_MAX_LINE_CHARS:
        return text[:GREP_MAX_LINE_CHARS] + "…"
    return text


def _grep_rg(rg: str, root: Path, pattern: str, file_glob: str, case_sensitive: bool,
             fixed_strings: bool, context: int, limit: int) -> str | None:
    """Run ripgrep when installed. Returns formatted output, or None if rg failed unexpectedly."""
    argv = [
        rg, "--line-number", "--no-heading", "--color=never",
        "--max-filesize", "2M",
    ]
    if not case_sensitive:
        argv.append("--ignore-case")
    if fixed_strings:
        argv.append("--fixed-strings")
    if context > 0:
        argv += ["-C", str(context)]
    if file_glob:
        argv += ["-g", file_glob]
    argv += ["--", pattern, "." if root.is_dir() else str(root)]
    cwd = str(root) if root.is_dir() else str(root.parent)
    try:
        proc = subprocess.run(
            argv, cwd=cwd, capture_output=True, text=True, timeout=TIME_BUDGET_S,
            stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace",
        )
    except subprocess.TimeoutExpired:
        raise ToolError(f"grep timed out after {int(TIME_BUDGET_S)} seconds; narrow the pattern or path.") from None
    except OSError:
        return None
    if proc.returncode == 1:
        return "No matches found."
    if proc.returncode not in (0, 1):
        err = (proc.stderr or proc.stdout or "").strip()
        if "regex" in err.lower() or "parse" in err.lower():
            raise ToolError(f"Invalid grep pattern: {err[:300]}")
        return None  # fall back to pure Python on unexpected rg error

    lines = proc.stdout.splitlines()
    out: list[str] = []
    size = 0
    matches = 0
    truncated = False
    single_file = root.is_file()
    for raw in lines:
        line = _clip_line(raw)
        if not single_file and line.startswith("./"):
            line = line[2:]
        if line == "--":
            entry = "--"
        else:
            is_match = bool(re.match(r"^(?:.+?:)?\d+:", line))
            if is_match:
                if matches >= limit:
                    truncated = True
                    break
                matches += 1
            entry = line
        b = len(entry.encode("utf-8")) + 1
        if out and size + b > GREP_MAX_BYTES:
            truncated = True
            break
        out.append(entry)
        size += b
    if not out:
        return "No matches found."
    body = "\n".join(out)
    if truncated:
        body += f"\n\n[Truncated at {matches} match(es) / {size} bytes; narrow the pattern, glob, or path.]"
    return body


def _grep_python(root: Path, pattern: str, file_glob: str, case_sensitive: bool,
                 fixed_strings: bool, context: int, limit: int) -> str:
    flags = 0 if case_sensitive else re.IGNORECASE
    try:
        regex = re.compile(re.escape(pattern) if fixed_strings else pattern, flags)
    except re.error as e:
        raise ToolError(f"Invalid grep pattern: {e}") from None
    file_re = glob_to_regex(file_glob) if file_glob else None
    deadline = time.monotonic() + TIME_BUDGET_S

    if root.is_file():
        files = [(root.name, str(root))]
    else:
        files = ((rel, full) for rel, full in walk(root, deadline) if not file_re or file_re.match(rel))

    out: list[str] = []
    size = 0
    matches = 0
    truncated = False
    timed_out = False

    for rel, full in files:
        if time.monotonic() > deadline:
            timed_out = True
            break
        try:
            if os.path.getsize(full) > GREP_MAX_FILE_BYTES:
                continue
            with open(full, "rb") as f:
                raw = f.read()
        except OSError:
            continue
        if b"\0" in raw[:4096]:
            continue
        lines = raw.decode("utf-8", "replace").splitlines()
        hit_indices = [idx for idx, ln in enumerate(lines) if regex.search(ln)]
        if not hit_indices:
            continue
        shown: set[int] = set()
        for idx in hit_indices:
            if matches >= limit:
                truncated = True
                break
            matches += 1
            lo = max(0, idx - context)
            hi = min(len(lines) - 1, idx + context)
            for j in range(lo, hi + 1):
                if j in shown:
                    continue
                shown.add(j)
                sep = ":" if j == idx else "-"
                entry = f"{rel}{sep}{j + 1}{sep}{_clip_line(lines[j])}"
                b = len(entry.encode("utf-8")) + 1
                if out and size + b > GREP_MAX_BYTES:
                    truncated = True
                    break
                out.append(entry)
                size += b
            if truncated:
                break
        if truncated:
            break

    if not out:
        return "No matches found." + (" (search stopped after 30 seconds; narrow the path)" if timed_out else "")
    body = "\n".join(out)
    notes = []
    if truncated:
        notes.append(f"truncated at {matches} match(es); narrow the pattern, glob, or path")
    if timed_out:
        notes.append("search stopped after 30 seconds; results may be incomplete")
    return body + (f"\n\n[{'; '.join(notes).capitalize()}.]" if notes else "")


def _grep(root: Path, pattern: str, file_glob: str, case_sensitive: bool,
          fixed_strings: bool, context: int, limit: int) -> str:
    rg = shutil.which("rg")
    if rg:
        res = _grep_rg(rg, root, pattern, file_glob, case_sensitive, fixed_strings, context, limit)
        if res is not None:
            return res
    return _grep_python(root, pattern, file_glob, case_sensitive, fixed_strings, context, limit)


async def grep(args: dict, ctx: ToolContext) -> str:
    pattern = str(args.get("pattern") or "")
    if not pattern:
        raise ToolError("`pattern` must not be empty.")
    root = _root(ctx, args.get("path"))
    file_glob = str(args.get("glob") or "").strip()
    case_sensitive = args.get("case_sensitive") is not False
    fixed_strings = args.get("fixed_strings") is True
    context = max(0, min(int(args.get("context") or 0), 5))
    limit = max(1, min(int(args.get("limit") or GREP_DEFAULT_LIMIT), GREP_MAX_LIMIT))
    return await asyncio.to_thread(_grep, root, pattern, file_glob, case_sensitive, fixed_strings, context, limit)


TOOLS = [
    Tool(
        name="glob",
        description=(
            "Find files by name with a glob pattern such as `**/*.kt`, `src/**/test_*.py` or "
            "`*.{json,yaml}`. `**` crosses directories; a pattern without `/` matches the file "
            "name at any depth. Returns paths relative to the search directory, most recently "
            "modified first, up to 1000. Skips .git, node_modules and similar directories."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Glob pattern to match files against"},
                "path": {"type": "string", "description": "Directory to search in (default: the working directory); returned paths are relative to it"},
                "limit": {"type": "number", "description": "Maximum number of files to return (default 1000)"},
            },
            "required": ["pattern"],
        },
        handler=glob,
    ),
    Tool(
        name="grep",
        description=(
            "Search file contents for a regex or literal pattern. Respects .gitignore and skips "
            "binary files and dependency directories, returning bounded `path:line:text` matches "
            "(default limit 100, capped at 25KB). Prefer this over running grep/rg in the shell."
        ),
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression (or literal string when fixed_strings is true) to search for"},
                "path": {"type": "string", "description": "File or directory to search in (default: the working directory)"},
                "glob": {"type": "string", "description": "Optional filename glob filter such as `*.py` or `src/**/*.ts`"},
                "case_sensitive": {"type": "boolean", "description": "Case-sensitive search (default: true)"},
                "fixed_strings": {"type": "boolean", "description": "Treat pattern as a literal string instead of regex (default: false)"},
                "context": {"type": "number", "description": "Context lines before and after each match (0-5, default 0)"},
                "limit": {"type": "number", "description": "Maximum number of matching lines to return (1-200, default 100)"},
            },
            "required": ["pattern"],
        },
        handler=grep,
    ),
]
