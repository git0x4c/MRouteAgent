"""The processing loop of one task: call the model, run the tools it asks for,
repeat until it answers without tool calls.

Three things can change the model mid-task:
- failover: a model failed twice, so it cools down and another takes over;
- busy swap: the model is at its concurrency limit and another has a free slot;
- compaction: the context is nearly full, so the history is replaced by a progress summary.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import json
import math
import os
import platform
import time
from typing import Any, Callable

import httpx

from . import attachments, llm, memory, runclock, scratch, skills
from .assistant import ASSISTANT_CALLER, prompt_section as assistant_prompt_section
from .schedules import schedule_tools
from .db import Database, exchange_model, voids_delivery
from .defaults import (ASSISTANT_COMPACTION_THRESHOLD, COMPACTION_ACK, COMPACTION_FOCUS, COMPACTION_PROMPT,
                       COMPACTION_REASON_FULL, COMPACTION_REASON_MANUAL, COMPACTION_RESUME,
                       COMPACTION_THRESHOLD_MAX, COMPACTION_THRESHOLD_MIN, DEFAULT_MODE_PROMPTS,
                       DEFAULT_PARALLEL_MEMORY, DEFAULT_SETTINGS,
                       DEFAULT_SYSTEM_PROMPT, GUIDANCE_LEAD, OVER_LIMIT_NOT_RUN, OVER_LIMIT_PROMPT,
                       OVER_LIMIT_REASONS, TASK_COMPACTION_THRESHOLD)
from .downstream import DownstreamManager
from .scheduler import Scheduler
from .tools import MODIFY_EXEC_TOOLS, ToolContext, ToolError, builtin_tools
from .tools import bgshell
from .tools import generate as generate_tools
from .tools import images as image_tools
from .tools.base import ToolResult
from .tasktools import INPUT_SCHEMAS, model_tool_name, task_tools
from .tools.shell import cached_versions, shell_notes

Emit = Callable[[str, dict], None]


class TaskFailed(Exception):
    """The task cannot continue; the message is the failure reason shown to the caller."""


class OverLimit(Exception):
    """The turn used up its steps or its time and wrapped up (ADR 0103).
    `conclusion` is what the model wrote when told to stop, empty when it wrote
    nothing or the wrap-up call failed; `reason` is the failure reason shown to
    the caller."""

    def __init__(self, conclusion: str, reason: str):
        super().__init__(reason)
        self.conclusion = conclusion
        self.reason = reason


def over_limit_reason(kind: str, limit: float) -> str:
    """The failure reason of a turn over its limit, as the caller sees it."""
    if kind == "steps":
        return f"Reached the limit of {int(limit)} steps."
    return f"Reached the time limit of {limit:g} seconds."


def load_settings(db: Database) -> dict[str, Any]:
    return {k: db.get_setting(k) for k in DEFAULT_SETTINGS}


INTERRUPTED = "[Interrupted before this tool call finished.]"
RETRY_DELAY_S = 5.0  # pinned retries wait 5/10/15s; an automatic same-model retry waits one fixed 5s
# A turn that waited for a slot or switched away from a busy model keeps out
# of the delivery flow. A call that failed and was retried on the same model
# counts once the turn succeeds: the person waited through the failure and the
# backoff (ADR 0052, 2026-11-30 revision). A turn ending in a timeout is still
# held to the stricter timeout rule (ADR 0100). Switching models is seen in the
# turn's model list, not here (see `voids_delivery`).


def non_retryable(status: int | None) -> bool:
    """A 4xx/5xx answer is the provider's verdict on this call: calling the same
    model again with the same request cannot change it, so it cools down at
    once instead of being retried (ADR 0102 revision, 2026-12-01). A timeout, a
    network error, an empty reply or an error inside the stream carries no
    status and stays retryable."""
    return status is not None and 400 <= status < 600


def cached_tokens(usage: dict | None) -> int:
    """Normalize provider cache-read usage without changing the trace payload."""
    usage = usage or {}
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and details.get("cached_tokens") is not None:
        return int(details.get("cached_tokens") or 0)
    return int(usage.get("prompt_cache_hit_tokens") or 0)


INSTRUCTION_FILES = ("AGENTS.md", "CLAUDE.md")
INSTRUCTION_BUDGET_CHARS = 24_000  # roughly 8k tokens for all files together


# Module-level override for the system instruction file (used by tests). When
# None, system_instructions_file() resolves it from the data directory.
SYSTEM_INSTRUCTIONS_FILE: str | None = None


def system_instructions_file() -> str:
    """The system instruction file: ``<data dir>/AGENTS.md``, beside the system
    skills (ADR 0030). One file for the whole service, editable in the panel's
    system settings; the seed copies it from the home once."""
    if SYSTEM_INSTRUCTIONS_FILE:
        return SYSTEM_INSTRUCTIONS_FILE
    from .skills import system_skills_dir
    return str(system_skills_dir().parent / "AGENTS.md")


def system_instructions() -> str:
    """The system instruction file's content, wrapped like the project's (no
    walk-up: it is one file, not a directory chain)."""
    try:
        with open(system_instructions_file(), encoding="utf-8", errors="replace") as f:
            text = f.read().strip()
    except OSError:
        return ""
    if not text:
        return ""
    return (
        "<system_instructions>\n"
        "This file is the system's own instruction file, written for agents working "
        "through this service. Follow what applies to your work; it does not widen "
        "what you were asked to do, and the rules above win where they conflict.\n\n"
        + text[:INSTRUCTION_BUDGET_CHARS] + "\n</system_instructions>"
    )


def project_instructions(cwd: str) -> str:
    """AGENTS.md / CLAUDE.md of the working directory and of its parents up to
    the repository root, so the agent follows the same project conventions as
    the caller. Outermost first, like the nesting of the rules themselves."""
    levels: list[list[tuple[str, str]]] = []  # one list per directory, innermost first
    path = os.path.abspath(cwd)
    for _ in range(8):
        here = []
        for name in INSTRUCTION_FILES:
            file = os.path.join(path, name)
            try:
                if os.path.isfile(file):
                    with open(file, encoding="utf-8", errors="replace") as f:
                        here.append((file, f.read().strip()))
            except OSError:
                pass
        levels.append(here)
        parent = os.path.dirname(path)
        if os.path.exists(os.path.join(path, ".git")) or parent == path:
            break
        path = parent
    found = [(file, text) for level in reversed(levels) for file, text in level if text]
    if not found:
        return ""
    parts, left = [], INSTRUCTION_BUDGET_CHARS
    for file, text in found:
        if left <= 0:
            parts.append(f"## {file}\n[Not shown: the budget for project instructions is used up. Read the file if you need it.]")
            continue
        if len(text) > left:
            text = text[:left] + f"\n[Truncated: showing {left} of {len(text)} characters. Read the file for the rest.]"
        left -= len(text)
        parts.append(f"## {file}\n{text}")
    return (
        "<project_instructions>\n"
        "These files were written for agents working in this directory. Follow what applies to "
        "your work, such as conventions, commands and layout. They do not widen what you were "
        "asked to do, and the rules above win where they conflict.\n\n"
        + "\n\n".join(parts) + "\n</project_instructions>"
    )


def session_options(session: dict | None) -> dict:
    """The session's own switches: MCP tools, skills, the system's skills, and
    each skill (skills.py)."""
    try:
        return skills.options(json.loads((session or {}).get("options") or "{}"))
    except ValueError:
        return skills.options(None)


def compaction_threshold(session: dict | None, mode: str, settings: dict) -> float:
    """The fraction of the context window at which a turn compacts in place
    with the current model (ADR 0059, 0102). An AgentTask has a fixed one. A
    chat turn (or compaction) of a conversation
    takes the conversation's own, else the default of its kind: the
    integration setting for an integration session, the chat setting for
    any other."""
    if mode not in ("chat", "compact") or not session or session.get("source") != "chat":
        return TASK_COMPACTION_THRESHOLD
    own = session_options(session).get("compaction_threshold")
    if own is not None:
        return float(own)
    key = "integration_compaction_threshold" if session.get("ext_source") else "compaction_threshold_chat"
    try:
        value = float(settings.get(key))
    except (TypeError, ValueError):
        return float(DEFAULT_SETTINGS[key])
    return min(COMPACTION_THRESHOLD_MAX, max(COMPACTION_THRESHOLD_MIN, value))


def turn_options(db: Database, session: dict | None, settings: dict) -> dict:
    """The switches a turn of this session works under. A conversation follows
    its own. An AgentTask (MCP, subtask, panel-created) follows the task
    settings and nothing else (ADR 0035): nothing of the project is loaded —
    no `.mcp.json`, no project skills, no AGENTS.md / CLAUDE.md — and the
    system's MCP servers, skills and instruction file are each given only
    when their task setting is on (all off by default). Whatever switches an
    older task session stored are not read."""
    if session and session["source"] == "chat":
        return session_options(session)
    system_skills = bool(settings.get("task_system_skills", False))
    return skills.options({
        "project_mcp": False,
        "system_mcp": bool(settings.get("task_system_mcp", False)),
        "skills": False,
        "system": system_skills,
        "project_instructions": False,
        "system_instructions": bool(settings.get("task_system_instructions", False)),
        "vision": bool(settings.get("task_vision", False)),  # the image switch of a task (ADR 0053)
        "image_gen": bool(settings.get("task_generate_image", True)),  # generation switch of a task (ADR 0091)
        "video_gen": bool(settings.get("task_generate_video", True)),  # generation switch of a task (ADR 0091)
        "memory": bool(settings.get("task_memory", True)),  # the memory switch of a task (ADR 0054)
        # the list `skills.enabled` filters: the system's alone, so the
        # working directory is never scanned for a task
        "_skills": skills.system_only(skills.system_off(db)) if system_skills else [],
    })


def images_switch(session: dict | None, settings: dict) -> bool:
    """The image switch of a turn (ADR 0053): a conversation's own, or the task
    setting — what `turn_options` says, without scanning any skills."""
    if session and session["source"] == "chat":
        return bool(session_options(session).get("vision"))
    return bool(settings.get("task_vision", False))


def extra_section(db: Database, session: dict | None, task: dict | None = None) -> str:
    """Append the assistant mode paragraph selected for this turn."""
    if session is not None and (session["caller"] or "") == ASSISTANT_CALLER:
        meta = task or {}
        if isinstance(meta.get("meta"), str):
            try:
                meta = {**meta, **json.loads(meta["meta"] or "{}")}
            except (TypeError, ValueError):
                pass
        return assistant_prompt_section(db, meta.get("trigger", "input_task"), meta.get("mode"))
    return ""


# The prompt preview (ADR 0033): the working directory is only known when a
# task is created, so it stays a variable, written like the template's own.
PREVIEW_CWD = "{cwd}"
PREVIEW_SESSION = "{session_id}"


def prompt_hash(content: str) -> str:
    """The fingerprint a stored prompt version is deduped by (ADR 0110)."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compose_system_prompt(db: Database, mode: str, tool_names: list[str],
                          guidance: list[dict] | None = None, fill_mode: bool = True) -> str:
    """The shared prompt with its sections filled in, kept the way a stored
    version keeps it (ADR 0110): everything the configuration decides is in —
    the mode section, the general tool discipline, the delegation, background,
    scratchpad, guidance, memory and image sections — while the session-level
    variables ({session_id}, {cwd}, {tools}, {date}, {os}, {shell}) stay
    placeholders for `render_system_prompt` to fill per turn. `{mode}` is
    filled with the section for this mode ("task" or "chat") unless
    `fill_mode` is false: an assistant turn fills it after the render, from
    the paragraph its trigger picks, so the paragraph's own template variables
    stay literal (ADR 0084). `guidance` lists the operation guidance entries
    the standing_guidance section is rendered with, newest first (ADR 0110);
    a turn without the memory tools loses that section and the memory one
    either way."""
    template = db.get_setting("system_prompt") or DEFAULT_SYSTEM_PROMPT
    section = db.get_setting(f"mode_prompt_{mode}") or DEFAULT_MODE_PROMPTS.get(mode, "")
    if "{mode}" not in template:
        template = template.rstrip() + "\n\n{mode}\n"
    if "{parallel_tools}" not in template:  # a prompt saved before the variable existed
        template = template.replace("{mode}", "{mode}\n\n{parallel_tools}", 1)
    if "{parallel_tasks}" not in template:  # a prompt saved before the variable existed
        template = template.replace("{parallel_tools}", "{parallel_tools}\n\n{parallel_tasks}", 1)
    if "{shell}" not in template:  # a prompt saved before shells were described
        template = template.rstrip() + "\n\n{shell}\n"
    if "{background_funs}" not in template:  # a prompt saved before background shells existed (ADR 0026)
        if "{shell}" in template:
            template = template.replace("{shell}", "{shell}\n{background_funs}", 1)
        else:
            template = template.rstrip() + "\n\n{background_funs}\n"
    if "{scratch}" not in template:  # a prompt saved before the scratchpad existed (ADR 0045)
        template = template.replace("{background_funs}", "{background_funs}\n{scratch}", 1)
    if "{vision}" not in template:  # a prompt saved before images existed (ADR 0053)
        if "{scratch}" in template:
            template = template.replace("{scratch}", "{scratch}\n{vision}", 1)
        else:
            template = template.rstrip() + "\n\n{vision}\n"
    if "{memory}" not in template:  # a prompt saved before memory existed (ADR 0054): right before {vision}
        template = template.replace("{vision}", "{memory}\n{vision}", 1)
    if "{guidance}" not in template:  # a prompt saved before the guidance existed (ADR 0110): right before {memory}
        if "{memory}" in template:
            template = template.replace("{memory}", "{guidance}\n{memory}", 1)
        elif "{vision}" in template:
            template = template.replace("{vision}", "{guidance}\n{vision}", 1)
        else:
            template = template.rstrip() + "\n\n{guidance}\n"
    if "{session_id}" not in template:  # the session id sits next to the working directory (ADR 0054)
        line = next((l for l in template.splitlines() if "{cwd}" in l), None)
        if line is not None:
            template = template.replace(line, line + "\nSession ID: {session_id}", 1)
        else:
            template = template.rstrip() + "\n\nSession ID: {session_id}\n"
    # The general tool discipline applies to every tool-bearing turn except
    # compaction, which is deliberately a no-tool turn. Everything this section
    # says about background shells is assembled from the tools actually offered
    # in this turn — the warning with the advice, so that a turn without the
    # background tools never reads a background it cannot use.
    if mode != "compact" and tool_names:
        parallel_tools = db.get_setting("mode_prompt_parallel_tools") or DEFAULT_MODE_PROMPTS["parallel_tools"]
        bg_start = next((n for n in ("bash_background", "powershell_background") if n in tool_names), "")
        if bg_start:
            bg_prefix = bg_start[:-len("_background")]
            background = ("\nWarning: background is not magic — in a serial one-call-per-turn workflow, "
                          "putting one command in the background only adds another polling round."
                          f"\nWhen a command is expected to take over 30 seconds, or is a test, build, or install, "
                          f"start it with `{bg_start}` and immediately send other independent calls. "
                          f"Later collect output and state with `{bg_prefix}_output`; use `{bg_prefix}_kill` when needed. "
                          "Background commands end with this session.")
            parallel_tools = parallel_tools.replace("{parallel_background}", background)
        else:  # no background tool this turn: the variable and the line it sits on go
            for chunk in ("\n\n{parallel_background}", "\n{parallel_background}", "{parallel_background}"):
                parallel_tools = parallel_tools.replace(chunk, "")
        template = template.replace("{parallel_tools}", parallel_tools)
    else:
        for chunk in ("{parallel_tools}\n\n", "{parallel_tools}\n", "{parallel_tools}"):
            template = template.replace(chunk, "")
    if model_tool_name("submit_tasks") in tool_names and mode != "compact":
        parallel = db.get_setting("mode_prompt_delegation") or DEFAULT_MODE_PROMPTS["delegation"]
        # What the section says about the sub-agent's memory follows the task
        # memory setting (ADR 0054): off, the bullet and its line go; a saved
        # section without the variable is used as it stands.
        if db.get_setting("task_memory"):
            parallel = parallel.replace("{parallel_memory}", DEFAULT_PARALLEL_MEMORY)
        else:
            for chunk in ("{parallel_memory}\n\n", "{parallel_memory}\n", "{parallel_memory}"):
                parallel = parallel.replace(chunk, "")
        template = template.replace("{parallel_tasks}", parallel)
    else:  # no task tools: the variable goes, with the line break (and blank line) around it
        # The variable now ends the template, so the blank line before it goes too:
        # otherwise the prompt ends with an empty line no section accounts for.
        for chunk in ("{parallel_tasks}\n\n", "\n\n{parallel_tasks}", "\n{parallel_tasks}",
                      "{parallel_tasks}\n", "{parallel_tasks}"):
            template = template.replace(chunk, "")
    # The background shell section goes where {background_funs} is, or the
    # variable goes altogether: a turn without the tools must not advertise them.
    bg_section = bgshell.prompt_section(tool_names)
    if bg_section:
        template = template.replace("{background_funs}", bg_section)
    else:
        for chunk in ("\n\n{background_funs}", "\n{background_funs}", "{background_funs}"):
            template = template.replace(chunk, "")
    # The scratchpad section likewise: only a turn that can create files is told where to.
    scratch_section = scratch.prompt_section(tool_names, db.path)
    if scratch_section:
        template = template.replace("{scratch}", scratch_section)
    else:
        for chunk in ("\n\n{scratch}", "\n{scratch}", "{scratch}"):
            template = template.replace(chunk, "")
    # The memory section: only a turn with the memory switch on, which is the
    # turn that has the memory tools (ADR 0054).
    if "memory_search" in tool_names:
        template = template.replace("{memory}", db.get_setting("mode_prompt_memory") or DEFAULT_MODE_PROMPTS["memory"])
    else:
        for chunk in ("\n\n{memory}", "\n{memory}", "{memory}"):
            template = template.replace(chunk, "")
    # The operation guidance (ADR 0110): the same switch as the memory tools,
    # the session's snapshot of the entries, newest first, as bare `#id text`
    # lines inside <standing_guidance>, ahead of the memory section; gone for
    # a turn without the tools or an empty list.
    if "memory_search" in tool_names and guidance:
        listed = "\n".join(f"#{e['id']} {e['text']}" for e in guidance)
        template = template.replace(
            "{guidance}", "<standing_guidance>\n" + GUIDANCE_LEAD + "\n" + listed + "\n</standing_guidance>")
    else:
        for chunk in ("\n\n{guidance}", "\n{guidance}", "{guidance}"):
            template = template.replace(chunk, "")
    # The image section: only a turn with the image switch on, which is the
    # turn that has view_image (ADR 0053).
    if image_tools.NAME in tool_names:
        template = template.replace("{vision}", db.get_setting("mode_prompt_vision") or DEFAULT_MODE_PROMPTS["vision"])
    else:
        for chunk in ("\n\n{vision}", "\n{vision}", "{vision}"):
            template = template.replace(chunk, "")
    if fill_mode:
        template = template.replace("{mode}", section)
    return template


def system_prompt(db: Database, mode: str, cwd: str, tool_names: list[str], options: dict | None = None,
                  session_id: str = "", extra: str = "", guidance: list[dict] | None = None) -> str:
    """The shared prompt composed and rendered fresh: the stored version's
    content with the session-level variables filled in and the per-turn parts
    appended. A session's turns do not run this every turn any more — they
    render the session's stored snapshot of the composed prompt (ADR 0110,
    `TaskManager.session_system_prompt`); this is the previews' and the
    estimates' path, which always shows the settings of right now. `extra` is
    an assistant turn's paragraph: it fills the `{mode}` slot after the render,
    so its own template variables stay literal (ADR 0084); the instruction
    files and the skills that `options` (see `turn_options`) leave on are
    appended after it."""
    assistant_mode = extra.lstrip().startswith("<mode>")
    prompt = render_system_prompt(
        compose_system_prompt(db, mode, tool_names, guidance=guidance, fill_mode=not assistant_mode),
        cwd, tool_names, session_id=session_id)
    if assistant_mode:
        prompt = prompt.replace("{mode}", extra)
        extra = ""
    return finish_system_prompt(db, prompt, cwd, tool_names, options, extra)


def finish_system_prompt(db: Database, prompt: str, cwd: str, tool_names: list[str],
                         options: dict | None = None, extra: str = "") -> str:
    """The parts read per turn, appended after the render: the instruction
    files the switches leave on — the system's own first, then the project's,
    the more specific rules sitting closer to the work (ADR 0030) — and the
    skills list, scanned in the working directory. `extra` goes last of all."""
    opts = options if options is not None else {}
    if opts.get("system_instructions", True):
        instructions = system_instructions()
        if instructions:
            prompt = prompt.rstrip() + "\n\n" + instructions + "\n"
    if opts.get("project_instructions", True):
        instructions = project_instructions(cwd)
        if instructions:
            prompt = prompt.rstrip() + "\n\n" + instructions + "\n"
    listed = skills.prompt_section(skills.enabled(cwd, options, skills.system_off(db)))
    if listed:
        prompt = prompt.rstrip() + "\n\n" + listed + "\n"
    if extra.strip():
        prompt = prompt.rstrip() + "\n\n" + extra.strip() + "\n"
    return prompt


def close_open_tool_calls(messages: list[dict]) -> list[dict]:
    """A turn can stop between a model's tool calls and their results (cancel,
    timeout, failure). Providers reject such a history, so the missing results
    are filled in before the history is stored for the next turn."""
    out: list[dict] = []
    for i, m in enumerate(messages):
        out.append(m)
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        answered = set()
        for later in messages[i + 1:]:
            if later["role"] != "tool":
                break
            answered.add(later.get("tool_call_id"))
        if answered and len(answered) < len(m["tool_calls"]):
            continue  # partially answered cannot happen: results are appended together
        if not answered:
            out += [{"role": "tool", "tool_call_id": c["id"], "content": INTERRUPTED} for c in m["tool_calls"]]
    return out


def render_system_prompt(template: str, cwd: str, tool_names: list[str],
                         versions: dict[str, str] | None = None, session_id: str = "") -> str:
    values = {
        "cwd": cwd,
        # the session's id sits next to the working directory: the same kind
        # of fact about the session, fixed for its whole life (ADR 0054)
        "session_id": session_id or "{session_id}",
        "date": datetime.date.today().isoformat(),
        "os": f"{platform.system()} {platform.release()}",
        "tools": ", ".join(tool_names),
        "shell": shell_notes(cwd, tool_names, cached_versions() if versions is None else versions),
    }
    out = template
    for key, value in values.items():  # plain replace: the prompt may contain other braces
        out = out.replace("{" + key + "}", value)
    return out


def model_label(model: dict) -> str:
    return f"{model['provider_name']}/{model['model']}"


def effort_label(model: dict) -> str:
    """The model's thinking strength as "param=value", or "" when none is set."""
    param = (model.get("effort_param") or "").strip()
    value = (model.get("effort_value") or "").strip()
    return f"{param}={value}" if param and value else ""


def session_started(session: dict | None) -> bool:
    """Whether the session has really started: a turn stores its history when
    it ends, so an empty history means the next turn is still the first one.
    A first turn has sent nothing to the provider and has no prompt cache to
    protect, so its prompt composes from the configuration of right now
    instead of holding the stored snapshot (ADR 0110) — an entry or a setting
    saved after the session was created still reaches it, and the info
    dialog's preview shows the current composition rather than pinning one."""
    return bool(session) and session.get("messages") not in (None, "", "[]")


def render_transcript(messages: list[dict], cap: int | None) -> str:
    """The history as plain text for the summarizer. `cap` limits each tool output.
    Images become placeholder lines with their ids (ADR 0053), which the
    summary is asked to keep."""
    parts = []

    def image_lines(m: dict) -> str:
        lines = []
        for image_id in m.get("_images") or []:
            lines.append(attachments.placeholder(image_id))
        return ("\n" + "\n".join(lines)) if lines else ""

    for m in messages:
        role = m["role"]
        if role == "system":
            continue
        if role == "user":
            parts.append(f"[TASK INSTRUCTION]\n{llm._text_of(m.get('content'))}{image_lines(m)}")
        elif role == "assistant":
            text = m.get("content") or ""
            if text:
                parts.append(f"[ASSISTANT]\n{text}")
            for tc in m.get("tool_calls") or []:
                fn = tc["function"]
                parts.append(f"[TOOL CALL {fn['name']}]\n{fn['arguments']}")
        elif role == "tool":
            text = m.get("content") or ""
            if cap is not None and len(text) > cap:
                text = text[: cap // 2] + f"\n[... {len(text) - cap} characters omitted ...]\n" + text[-cap // 2:]
            parts.append(f"[TOOL RESULT]\n{text}{image_lines(m)}")
    return "\n\n".join(parts)


# Soft trimming (observation masking): batch-fold old oversized tool outputs and
# superseded file reads before triggering a full LLM compaction.
SOFT_TRIM_KEEP_RECENT = 6
SOFT_TRIM_MIN_CHARS = 2048
SOFT_TRIM_STALE_READ_MIN_CHARS = 400
SOFT_TRIM_MIN_SAVED_TOKENS = 400
_TRIMMED_PREFIX = "[Trimmed "


def _brief_tool_target(name: str, args: dict) -> str:
    """Compact identifier of what a tool call operated on, for trimmed placeholders."""
    if name in ("read", "write", "edit"):
        path = str(args.get("path") or "").strip()
        offset = args.get("offset")
        limit = args.get("limit")
        if path and (offset or limit):
            return f"{path} offset={offset or 1}" + (f" limit={limit}" if limit else "")
        return path
    if name in ("bash", "powershell", "bash_background", "powershell_background"):
        cmd = " ".join(str(args.get("command") or "").split())
        return (cmd[:77] + "...") if len(cmd) > 80 else cmd
    if name == "web_fetch":
        urls = args.get("urls") or args.get("url") or ""
        if isinstance(urls, list):
            urls = ", ".join(str(u) for u in urls[:2]) + (f" (+{len(urls) - 2})" if len(urls) > 2 else "")
        text = str(urls)
        return (text[:77] + "...") if len(text) > 80 else text
    if name in ("web_search", "glob", "memory_search"):
        q = str(args.get("query") or args.get("pattern") or "").strip()
        return (q[:77] + "...") if len(q) > 80 else q
    for key in ("path", "url", "query", "pattern", "id", "ids"):
        if args.get(key):
            val = str(args[key]).strip()
            return (val[:77] + "...") if len(val) > 80 else val
    return ""


def _norm_file_key(path: str) -> str:
    p = path.strip()
    return os.path.normpath(p) if p else ""


def soft_trim_messages(
    messages: list[dict],
    *,
    keep_recent_tools: int = SOFT_TRIM_KEEP_RECENT,
    min_chars: int = SOFT_TRIM_MIN_CHARS,
    stale_read_min_chars: int = SOFT_TRIM_STALE_READ_MIN_CHARS,
) -> tuple[list[dict], int]:
    """Batch-fold old oversized tool outputs and superseded file reads in place.

    Leaves the most recent `keep_recent_tools` tool results untouched so active
    working context stays intact, and never mutates the input message dicts.
    Returns `(new_messages, trimmed_count)`.
    """
    call_meta: dict[str, tuple[str, dict]] = {}
    tool_indices: list[int] = []
    latest_file_op: dict[str, int] = {}

    for idx, m in enumerate(messages):
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                cid = tc.get("id") or ""
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                raw_args = fn.get("arguments") or ""
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else {}
                    if not isinstance(parsed, dict):
                        parsed = {}
                except ValueError:
                    parsed = {}
                if cid:
                    call_meta[cid] = (name, parsed)
        elif role == "tool":
            tool_indices.append(idx)
            cid = m.get("tool_call_id") or ""
            name, parsed = call_meta.get(cid, ("", {}))
            if name in ("read", "edit", "write"):
                key = _norm_file_key(str(parsed.get("path") or ""))
                if key:
                    latest_file_op[key] = idx

    if len(tool_indices) <= keep_recent_tools:
        return messages, 0

    cutoff_idx = tool_indices[-keep_recent_tools]
    out: list[dict] = []
    trimmed = 0
    for idx, m in enumerate(messages):
        if idx >= cutoff_idx or m.get("role") != "tool" or m.get("_images"):
            out.append(m)
            continue
        content = m.get("content")
        if not isinstance(content, str) or content.startswith(_TRIMMED_PREFIX):
            out.append(m)
            continue
        cid = m.get("tool_call_id") or ""
        name, parsed = call_meta.get(cid, ("tool", {}))
        file_key = _norm_file_key(str(parsed.get("path") or "")) if name == "read" else ""
        is_stale_read = bool(file_key and latest_file_op.get(file_key, -1) > idx
                             and len(content) >= stale_read_min_chars)
        is_oversized = len(content) >= min_chars
        if not (is_stale_read or is_oversized):
            out.append(m)
            continue

        target = _brief_tool_target(name, parsed)
        label = f"{name}({target})" if target else name
        if is_stale_read:
            note = (f"[Trimmed stale {label}: {len(content)} chars omitted because the file was "
                    f"read or modified later; call read if needed.]")
        elif name == "read":
            note = (f"[Trimmed {label}: {len(content)} chars omitted to save context; "
                    f"call read with offset/limit if needed.]")
        else:
            saved_path = ""
            marker = "Full output: "
            pos = content.rfind(marker)
            if pos != -1:
                tail = content[pos + len(marker):].splitlines()[0].rstrip("]. ")
                if tail:
                    saved_path = f" Full output: {tail}."
            note = (f"[Trimmed {label}: {len(content)} chars omitted to save context."
                    f"{saved_path} Re-run if needed.]")
        out.append({**m, "content": note})
        trimmed += 1

    return (out, trimmed) if trimmed else (messages, 0)


# Loop / doom-loop detection: catches repeated identical tool calls or
# consecutive tool error streaks and injects a cache-friendly steering nudge.
LOOP_EXACT_REPEAT = 3
LOOP_ERROR_STREAK = 4
LOOP_WINDOW = 8
LOOP_MAX_WARNINGS = 2
_POLLING_TOOLS = frozenset({
    "bash_output", "powershell_output", "image_status", "video_status",
    model_tool_name("wait"), model_tool_name("status"), "wait", "status",
})


def _canonical_args_hash(raw_args: str) -> str:
    try:
        obj = json.loads(raw_args) if raw_args and raw_args.strip() else {}
        norm = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except ValueError:
        norm = (raw_args or "").strip()
    return hashlib.sha1(norm.encode("utf-8", "replace")).hexdigest()[:16]


class LoopDetector:
    """Tracks recent tool invocations in one turn and flags doom-loops."""

    def __init__(self, *, exact_repeat: int = LOOP_EXACT_REPEAT,
                 error_streak: int = LOOP_ERROR_STREAK,
                 max_warnings: int = LOOP_MAX_WARNINGS):
        self.exact_repeat = exact_repeat
        self.error_streak = error_streak
        self.max_warnings = max_warnings
        self.warnings = 0
        self._recent: list[tuple[str, str]] = []
        self._err_tool = ""
        self._err_count = 0

    def record(self, step_calls: list[tuple[str, str, bool]]) -> dict | None:
        """Feed `[(tool_name, raw_args, is_error), ...]` for one step.

        Returns a warning dict `{"kind", "tool", "count"}` when a loop is
        detected (at most `max_warnings` times per turn), else None.
        """
        if self.warnings >= self.max_warnings or not step_calls:
            return None
        step_fps: list[tuple[str, str]] = []
        for name, raw_args, is_error in step_calls:
            if name not in _POLLING_TOOLS:
                fp = (name, _canonical_args_hash(raw_args))
                self._recent.append(fp)
                step_fps.append(fp)
            if is_error:
                if name == self._err_tool:
                    self._err_count += 1
                else:
                    self._err_tool = name
                    self._err_count = 1
            else:
                # Any successful call breaks a pure error streak for that tool,
                # and a successful edit/write resets error tracking altogether.
                if name in ("edit", "write") or name == self._err_tool:
                    self._err_tool = ""
                    self._err_count = 0
        if len(self._recent) > LOOP_WINDOW:
            self._recent = self._recent[-LOOP_WINDOW:]

        for fp in dict.fromkeys(step_fps):
            cnt = self._recent.count(fp)
            if cnt >= self.exact_repeat:
                self.warnings += 1
                self._recent.clear()
                self._err_tool = ""
                self._err_count = 0
                return {"kind": "exact_repeat", "tool": fp[0], "count": cnt}

        if self._err_tool and self._err_count >= self.error_streak:
            info = {"kind": "error_streak", "tool": self._err_tool, "count": self._err_count}
            self.warnings += 1
            self._recent.clear()
            self._err_tool = ""
            self._err_count = 0
            return info
        return None


def _loop_warning_message(info: dict) -> str:
    if info["kind"] == "exact_repeat":
        return (f"[Loop detected: you called `{info['tool']}` {info['count']} times with identical arguments. "
                "Stop repeating the same call; inspect the earlier output, re-read the relevant section if needed, "
                "and try a different approach or report the blocker.]")
    return (f"[Loop detected: `{info['tool']}` failed {info['count']} times in a row. "
            "Pause and diagnose the root cause from the error messages instead of retrying the same pattern.]")


class Agent:
    def __init__(self, db: Database, scheduler: Scheduler, downstream: DownstreamManager | None = None,
                 http_client: httpx.AsyncClient | None = None, project_mcp=None):
        self.db = db
        self.scheduler = scheduler
        self.downstream = downstream
        self.project_mcp = project_mcp
        self.http = http_client
        # The TaskManager attaches itself here after construction (avoids a
        # circular import); the task tools reach the queue through it.
        self.manager: Any = None
        # The AssistantManager likewise (app.py); the assistant session's
        # turns get its outbound tool when the allowlist has entries (ADR 0073).
        self.assistant: Any = None
        self.store = attachments.Store(db)  # the image files and rows (ADR 0053)
        self.memory = memory.Memory(db.path)  # memory entries (ADR 0054)
        # Per-session cache of finished instruction sections (keyed by session id ->
        # (cache_key, text)) so editing AGENTS.md mid-conversation does not silently
        # invalidate the provider's warm prompt cache until compaction / switch change / day rollover.
        self._instruction_cache: dict[str, tuple[tuple, str]] = {}

    def toolset(self, session: dict | None, settings: dict, ctx: ToolContext) -> tuple[dict, list[dict]]:
        """The tools a turn of this session gets: (handlers by name, schemas)."""
        handlers: dict[str, Callable[[dict], Any]] = {}
        schemas: list[dict] = []
        # The common modify-and-execute switch: whether the turn gets the tools
        # that change files, run commands or run SQL on a database file
        # (MODIFY_EXEC_TOOLS; execute_sql: ADR 0055). A conversation follows
        # its own switch, a task (MCP, subtask, panel-created) the task setting
        # — task sessions carry no switches of their own. Off: the prompt's
        # Available-tools line and shell notes lose them along with the tools.
        modify_exec = (session_options(session).get("modify_exec", True) if session and session["source"] == "chat"
                       else bool(settings.get("task_modify_exec", True)))
        tools = builtin_tools(settings)
        if not modify_exec:
            tools = [t for t in tools if t.name not in MODIFY_EXEC_TOOLS]
        for tool in tools:
            handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
            schemas.append(tool.schema())
        # The switches of this turn: a conversation's own, or the task settings
        # (ADR 0035: a task gets nothing of the project, and the system's MCP
        # servers and skills only when the task settings say so).
        opts = turn_options(self.db, session, settings)
        # view_image comes with the image switch, whatever model is in use, so
        # the tool list stays the same when the turn changes models (ADR 0053).
        if opts.get("vision"):
            tool = image_tools.VIEW_IMAGE
            handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
            schemas.append(tool.schema())
        # Generation (ADR 0091): a pair appears once its own service card has
        # an address — a tool with no service behind it would only fail. The
        # two cards are independent; the session switches come with ticket 05.
        image_enabled = opts.get("image_gen", False)
        if image_enabled and (self.db.get_generation_service("image").get("base_url") or "").strip():
            for tool in generate_tools.image_tools(settings):
                handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
                schemas.append(tool.schema())
        video_enabled = opts.get("video_gen", False)
        if video_enabled and (self.db.get_generation_service("video").get("base_url") or "").strip():
            for tool in generate_tools.video_tools(settings):
                handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
                schemas.append(tool.schema())
        # The skills the switches leave on are loaded by the model itself,
        # through a tool, when their description fits the work (the prompt
        # lists them: skills.prompt_section).
        available = skills.enabled(ctx.cwd, opts, skills.system_off(self.db))
        if available:
            async def load_skill(args: dict, found=available) -> tuple[str, bool]:
                return skills.run_tool(args, found)
            handlers[skills.SKILL_TOOL] = load_skill
            schemas.append(skills.tool_schema(available))
        # Scheduled-task tools belong to conversations only: a person asks in
        # natural language and the model registers the schedule for this
        # session. The session's switch hides the tools; MCP task sessions
        # never see them.
        if session and session["source"] == "chat" and opts.get("schedules", True):
            for tool in schedule_tools(self.db):
                handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
                schemas.append(tool.schema())
        # The assistant's outbound (ADR 0073): only the resident sentinel's
        # conversation gets send_message, and only when the allowlist is
        # non-empty and the integrations are on.
        if (session and (session.get("caller") or "") == ASSISTANT_CALLER
                and self.assistant is not None):
            tool = self.assistant.outbound_tool()
            handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
            schemas.append(tool.schema())
        # Background shell tools (ADR 0026): a conversation follows its own
        # switch, a task (MCP, subtask, panel-created) the task setting — task
        # sessions carry no switches of their own.
        if (opts.get("bash_bg", True) if session and session["source"] == "chat"
                else bool(settings.get("task_bash_background", True))):
            for tool in bgshell.background_tools(settings):
                handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
                schemas.append(tool.schema())
        # The memory tools (ADR 0054): a conversation follows its own memory
        # switch, a task the task setting (turn_options); both on by default.
        # Independent of the modify-and-execute switch.
        if opts.get("memory"):
            for tool in memory.memory_tools(self.memory):
                handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
                schemas.append(tool.schema())
        # The task tools go to top-level turns — chat messages only: no AgentTask
        # may start AgentTasks of its own (ADR 0035) — whose sub-agents switch
        # (`tasks`) is on. Nothing else decides it: not the MCP switches, which
        # are about downstream servers alone (ADR 0014, revised).
        top_level = bool(self.manager is not None and session and session["source"] == "chat"
                         and opts.get("tasks", True))
        # A downstream server configured under this service's own name would
        # produce the task tools' names; those stay with the task tools.
        reserved = {model_tool_name(name) for name in INPUT_SCHEMAS} if top_level else set()
        seen_mcp: set[str] = set()
        mcp_entries: list[tuple[str, dict, Callable]] = []
        # Project MCP tools first: a project server of the same name wins over a
        # system one, matching the skill rule.
        if opts.get("project_mcp", True) and self.project_mcp is not None:
            for name, schema, conn, original in self.project_mcp.tools_for(ctx.cwd):
                if name in handlers or name in reserved or name in seen_mcp:
                    continue
                seen_mcp.add(name)
                mcp_entries.append((name, schema, lambda args, c=conn, o=original: self.project_mcp.call(c, o, args)))
        if opts.get("system_mcp", True) and self.downstream:
            for name, schema, conn, original in self.downstream.tools():
                if name in handlers or name in reserved or name in seen_mcp:
                    continue
                seen_mcp.add(name)
                mcp_entries.append((name, schema, lambda args, c=conn, o=original: self.downstream.call(c, o, args)))

        defer_threshold = int(settings.get("mcp_defer_threshold") or 0)
        if defer_threshold > 0 and len(mcp_entries) > defer_threshold:
            available_mcp = {name: (schema, fn) for name, schema, fn in mcp_entries}
            raw_loaded = opts.get("_loaded_mcp_tools") or []
            loaded_list = [n for n in dict.fromkeys(raw_loaded) if isinstance(n, str) and n in available_mcp]
            state: dict[str, Any] = {
                "available": available_mcp,
                "loaded": loaded_list,
                "dirty": False,
                "catalog": self._mcp_catalog_section(mcp_entries),
            }
            ctx.mcp_deferred = state
            for name in loaded_list:
                schema, fn = available_mcp[name]
                handlers[name] = fn
                schemas.append(schema)
            loader = self._mcp_loader_tool(session, state)
            handlers[loader.name] = lambda args, t=loader: self._run_builtin(t, args, ctx)
            schemas.append(loader.schema())
        else:
            ctx.mcp_deferred = None
            for name, schema, fn in mcp_entries:
                handlers[name] = fn
                schemas.append(schema)
        # The task tools are this service's own, dispatched in process: the
        # sub-agents switch and the top-level rule alone decide them.
        if top_level:
            for tool in task_tools(self.db):
                handlers[tool.name] = lambda args, t=tool: self._run_builtin(t, args, ctx)
                schemas.append(tool.schema())
        return handlers, schemas

    @staticmethod
    def _mcp_catalog_section(mcp_entries: list[tuple[str, dict, Callable]]) -> str:
        lines = [
            "<mcp_tools_available>",
            "Additional MCP tools are available on demand. Call `load_mcp_tools` with exact tool names "
            "(or a server name / `mcp__<server>__` prefix) to load their schemas before calling them:",
        ]
        for name, schema, _ in mcp_entries:
            desc = " ".join(str((schema.get("function") or {}).get("description") or "").split())
            if len(desc) > 120:
                desc = desc[:117].rstrip() + "..."
            lines.append(f"- {name}: {desc}" if desc else f"- {name}")
        lines.append("</mcp_tools_available>")
        return "\n".join(lines)

    def _save_loaded_mcp_tools(self, session: dict | None, loaded: list[str]) -> None:
        if not session or not session.get("id"):
            return
        row = self.db.get_session(session["id"])
        if row is None:
            return
        try:
            opts = json.loads(row.get("options") or "{}")
            if not isinstance(opts, dict):
                opts = {}
        except ValueError:
            opts = {}
        if loaded:
            opts["_loaded_mcp_tools"] = list(loaded)
        else:
            opts.pop("_loaded_mcp_tools", None)
        self.db.update_session(session["id"], options=json.dumps(opts, ensure_ascii=False))

    def _mcp_loader_tool(self, session: dict | None, state: dict[str, Any]):
        from .tools.base import Tool

        async def _load(args: dict, _ctx: ToolContext) -> str:
            raw = args.get("names")
            if isinstance(raw, str):
                raw = [raw]
            if not isinstance(raw, list) or not raw:
                raise ToolError("`names` must be a non-empty array of MCP tool names or server prefixes.")
            available: dict[str, tuple[dict, Callable]] = state["available"]
            already = set(state["loaded"])
            matched: list[str] = []
            unknown: list[str] = []
            for item in raw:
                token = str(item or "").strip()
                if not token:
                    continue
                if token in available:
                    matched.append(token)
                    continue
                prefix = token if token.startswith("mcp__") else f"mcp__{token}__"
                if not prefix.endswith("__"):
                    prefix += "__"
                prefixed = sorted(n for n in available if n.startswith(prefix))
                if prefixed:
                    matched.extend(prefixed)
                else:
                    unknown.append(token)
            newly = [n for n in dict.fromkeys(matched) if n not in already]
            if newly:
                state["loaded"].extend(newly)
                state["dirty"] = True
                self._save_loaded_mcp_tools(session, state["loaded"])
            if not matched:
                raise ToolError(f"No matching MCP tools found for: {', '.join(unknown)}. Check <mcp_tools_available>.")
            parts = []
            if newly:
                parts.append(f"Loaded {len(newly)} MCP tool(s): {', '.join(newly)}. You can call them on your next step.")
            else:
                parts.append(f"Already loaded: {', '.join(dict.fromkeys(matched))}.")
            if unknown:
                parts.append(f"Unknown: {', '.join(unknown)}.")
            return " ".join(parts)

        return Tool(
            name="load_mcp_tools",
            description=(
                "Load full schemas for deferred MCP tools listed under <mcp_tools_available>. "
                "Pass exact tool names (e.g. `mcp__github__list_issues`) or a server name/prefix "
                "(e.g. `github`) to activate all tools from that server for this session."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "description": "MCP tool names or server names/prefixes to load.",
                    },
                },
                "required": ["names"],
            },
            handler=_load,
        )

    def _snapshot_content(self, session: dict | None, mode: str, tool_names: list[str],
                          refresh: bool = False, fill_mode: bool = True) -> str:
        """The version text this turn's system prompt is rendered from, the
        session's stored snapshot of the composed prompt (ADR 0110). It is
        recomposed from the configuration of right now — and stored — when
        the session has none (a new session, or one from before the feature),
        when it has not started yet (no stored history: the next turn is its
        first, with no cache to protect, so the composition is never held and
        the preview stays current), when its own switches were saved since
        (its prompt changes anyway), when `refresh` forces it (a compaction:
        the history swap broke the cache anyway), and when the snapshot was
        composed on an earlier day: the date line of a new day breaks the
        provider cache regardless, so the refresh costs nothing and the global
        changes — the prompts, the guidance entries — reach the session there.
        In between the snapshot holds, so no edit ever breaks a warm cache. A
        session of None composes without storing, for the previews and the
        estimates."""
        if session is None:
            entries = self.memory.guidance_entries() if "memory_search" in tool_names else None
            return compose_system_prompt(self.db, mode, tool_names, guidance=entries,
                                         fill_mode=fill_mode)
        snap = None if refresh else self.db.get_prompt_snapshot(session["id"])
        if (snap is not None and not snap["stale"] and session_started(session)
                and time.localtime(snap["updated_at"])[:3] == time.localtime()[:3]):
            version = self.db.get_system_prompt(snap["prompt_id"])
            if version:
                return version["content"]
        entries = self.memory.guidance_entries() if "memory_search" in tool_names else None
        content = compose_system_prompt(self.db, mode, tool_names, guidance=entries,
                                        fill_mode=fill_mode)
        self.db.save_prompt_snapshot(session["id"],
                                     self.db.save_system_prompt(content, prompt_hash(content)))
        return content

    def _session_instructions_suffix(self, session: dict | None, cwd: str, options: dict,
                                     *, refresh: bool = False) -> str:
        """Read system/project instructions, holding a per-session snapshot once the
        session has started so mid-turn edits to AGENTS.md do not break a warm cache."""
        opts = options if options is not None else {}
        want_sys = bool(opts.get("system_instructions", True))
        want_proj = bool(opts.get("project_instructions", True))
        if not want_sys and not want_proj:
            return ""
        sid = (session or {}).get("id") or ""
        today = time.localtime()[:3]
        snap = self.db.get_prompt_snapshot(sid) if sid else None
        cache_key = (want_sys, want_proj, cwd, today, snap["prompt_id"] if snap else 0)
        if sid and not refresh and session_started(session) and not (snap and snap["stale"]):
            cached = self._instruction_cache.get(sid)
            if cached is not None and cached[0] == cache_key:
                return cached[1]
        parts: list[str] = []
        if want_sys:
            ins = system_instructions()
            if ins:
                parts.append(ins)
        if want_proj:
            ins = project_instructions(cwd)
            if ins:
                parts.append(ins)
        rendered = "\n\n".join(parts)
        if sid:
            self._instruction_cache[sid] = (cache_key, rendered)
        return rendered

    def session_system_prompt(self, session: dict | None, mode: str, cwd: str, tool_names: list[str],
                              options: dict, task: dict | None = None, refresh: bool = False,
                              mcp_catalog: str = "") -> str:
        """The system prompt of a turn, rendered from the session's stored
        snapshot of the composed prompt (ADR 0110, `_snapshot_content`). The
        session-level variables render per turn, so the date rolls over by
        itself; instruction files are snapshotted per started session to protect
        warm prompt caches. An assistant turn fills the `{mode}` slot from the
        paragraph its trigger picks after the render, keeping the paragraph's
        own template variables literal (ADR 0084)."""
        extra = extra_section(self.db, session, task) if session is not None else ""
        content = self._snapshot_content(session, mode, tool_names, refresh=refresh,
                                         fill_mode=not extra.lstrip().startswith("<mode>"))
        prompt = render_system_prompt(content, cwd, tool_names,
                                      session_id=(task or {}).get("session_id") or (session or {}).get("id") or "")
        if extra.lstrip().startswith("<mode>"):
            prompt = prompt.replace("{mode}", extra)
            extra = ""
        ins_block = self._session_instructions_suffix(session, cwd, options, refresh=refresh)
        if ins_block:
            prompt = prompt.rstrip() + "\n\n" + ins_block + "\n"
        listed = skills.prompt_section(skills.enabled(cwd, options, skills.system_off(self.db)))
        if listed:
            prompt = prompt.rstrip() + "\n\n" + listed + "\n"
        if mcp_catalog:
            prompt = prompt.rstrip() + "\n\n" + mcp_catalog + "\n"
        if extra.strip():
            prompt = prompt.rstrip() + "\n\n" + extra.strip() + "\n"
        return prompt

    def refresh_session_prompt(self, session: dict, mode: str, tool_names: list[str]) -> None:
        """Recompose and store the session's prompt snapshot now (ADR 0110):
        manual compaction replaces the whole history, so the prompt cache is
        gone anyway — the newest configuration rides along for free."""
        self._instruction_cache.pop(session["id"], None)
        extra = extra_section(self.db, session)
        self._snapshot_content(session, mode, tool_names, refresh=True,
                               fill_mode=not extra.lstrip().startswith("<mode>"))

    def describe(self, session: dict, mode: str) -> dict:
        """What the next turn of this session would be given: the system prompt
        the tool names, the tool definitions as text, and a token estimate of
        prompt plus definitions (ADR 0033). The prompt comes from the session's
        stored snapshot, refreshed by the same rules a turn applies (ADR 0110),
        so this is the prompt the next turn would really send — and a session
        that has not started yet composes from the configuration of right now,
        so entries and settings saved after it was created show up here."""
        settings = load_settings(self.db)
        ctx = ToolContext(cwd=session["cwd"], settings=settings, db=self.db)
        handlers, schemas = self.toolset(session, settings, ctx)
        mcp_catalog = (ctx.mcp_deferred or {}).get("catalog") or ""
        prompt = self.session_system_prompt(session, mode, session["cwd"], list(handlers),
                                            turn_options(self.db, session, settings),
                                            mcp_catalog=mcp_catalog)
        return {"system_prompt": prompt, "tools": list(handlers),
                "tool_definitions": json.dumps(schemas, ensure_ascii=False, indent=2),
                "preview_tokens": llm.estimate_tokens(prompt + json.dumps(schemas, ensure_ascii=False))}

    def preview_task(self) -> dict:
        """What an AgentTask would be given under the settings of right now
        (ADR 0033): the system prompt, the tool definitions as text, and a
        token estimate of the two. Every AgentTask gets the same (ADR 0035);
        only the working directory, which the caller names, is a variable."""
        settings = load_settings(self.db)
        return self._preview({"source": "mcp", "cwd": PREVIEW_CWD, "options": "{}"}, "task", settings,
                             bool(settings.get("task_system_mcp", False)),
                             bool(settings.get("task_system_skills", False)))

    def preview_integration(self, options: str) -> dict:
        """What a turn of an integration session would be given under the
        integration settings of right now (ADR 0058), the same three parts as
        the AgentTask preview: every integration session runs under the same
        settings, so one preview covers them all. `options` are the session
        options those settings make (integrations.session_fields)."""
        settings = load_settings(self.db)
        opts = json.loads(options)
        return self._preview({"source": "chat", "cwd": PREVIEW_CWD, "options": options}, "chat", settings,
                             bool(opts.get("system_mcp")), bool(opts.get("system")))

    def preview_assistant(self, trigger: str) -> dict:
        """What a turn of the assistant session would be given under the
        settings of right now (ADR 0083), the same three parts as the other
        previews. The trigger picks the mode paragraph (ADR 0073): it lives in
        the system prompt, rebuilt every turn, so the preview shows it there —
        the history stores only the trigger content."""
        settings = load_settings(self.db)
        # The resident session's own switches when it exists; before it does,
        # the overrides ensure_session() applies over the panel defaults
        # (assistant.py) — the estimate then matches the session's creation.
        sid = str(self.db.get_setting("assistant_session_id") or "")
        row = self.db.get_session(sid) if sid else None
        options = row["options"] if row and not row["deleted_at"] else json.dumps(
            {"schedules": False, "max_steps": 90, "timeout_s": 0,
             "compaction_threshold": ASSISTANT_COMPACTION_THRESHOLD})
        opts = json.loads(options)
        extra = assistant_prompt_section(self.db, "idle_inspection" if trigger == "heartbeat" else "input_task")
        return self._preview({"source": "chat", "caller": ASSISTANT_CALLER, "cwd": PREVIEW_CWD,
                              "options": options}, "chat", settings,
                             bool(opts.get("system_mcp")), bool(opts.get("system")), extra=extra)

    def _preview(self, session: dict, mode: str, settings: dict, system_mcp_on: bool,
                 system_skills_on: bool, extra: str = "") -> dict:
        ctx = ToolContext(cwd=PREVIEW_CWD, settings=settings, db=self.db)
        handlers, schemas = self.toolset(session, settings, ctx)
        prompt = system_prompt(self.db, mode, PREVIEW_CWD, list(handlers),
                               turn_options(self.db, session, settings), PREVIEW_SESSION, extra=extra,
                               guidance=self.memory.guidance_entries())
        mcp_catalog = (ctx.mcp_deferred or {}).get("catalog") or ""
        if mcp_catalog:
            prompt = prompt.rstrip() + "\n\n" + mcp_catalog + "\n"
        # The session id is only known when a task is created, too (ADR 0054).
        variables = [PREVIEW_CWD] + ([PREVIEW_SESSION] if PREVIEW_SESSION in prompt else [])
        counted = prompt + json.dumps(schemas, ensure_ascii=False)
        for name in variables:
            counted = counted.replace(name, "")
        # Where the definitions come from, so nobody takes the built-in tools
        # for MCP ones: an AgentTask always has the built-in tools, and the
        # other two groups only when their task setting is on.
        names = list(handlers)
        mcp_tools = [n for n in names if n.startswith("mcp__")]
        deferred_count = len((ctx.mcp_deferred or {}).get("available") or {})
        groups = {
            "builtin": len(names) - len(mcp_tools) - (skills.SKILL_TOOL in names) - ("load_mcp_tools" in names),
            "system_mcp": deferred_count if deferred_count else len(mcp_tools), "system_mcp_on": system_mcp_on,
            "system_skills": len(skills.enabled(PREVIEW_CWD, turn_options(self.db, session, settings),
                                                skills.system_off(self.db))),
            "system_skills_on": system_skills_on,
        }
        return {"system_prompt": prompt, "tools": json.dumps(schemas, ensure_ascii=False, indent=2),
                "tool_groups": groups, "variables": variables, "tokens": llm.estimate_tokens(counted)}

    async def run(self, task: dict, emit: Emit, time_limit: float = 0) -> str:
        """Run one turn and return its answer. `time_limit` (seconds, 0 for
        none) is soft: once it has passed, the step in progress finishes and
        the turn wraps up the way a turn at its step limit does, raising
        OverLimit (ADR 0103). A compaction has no steps and ignores it."""
        # The turn's clock starts here, the moment the task manager starts it
        # running (`started_at`): connecting its MCP servers and building its
        # prompt count too. It is the run clock - the hours the computer slept
        # do not count, for the time limit or the delivery time (ADR 0103).
        since = runclock.now()
        settings = load_settings(self.db)
        ctx = ToolContext(cwd=task["cwd"], settings=settings, manager=self.manager, task=task, db=self.db)
        session = self.db.get_session(task["session_id"])
        # The turn's images (ADR 0053): whether its image switch is on, and the
        # model in use, which the loop keeps up to date.
        images = attachments.TurnImages(self.store, images_switch(session, settings), task.get("id"))
        ctx.images = images
        # The project's .mcp.json servers serve conversations only (ADR 0035).
        if self.project_mcp is not None and session and session["source"] == "chat":
            try:
                await self.project_mcp.ensure(task["cwd"])
            except Exception:
                pass
        handlers, schemas = self.toolset(session, settings, ctx)

        # A task is one turn of a session: it continues from the session's history
        # and leaves the history behind for the next turn. The system prompt is
        # rendered from the session's stored snapshot, refreshed by the snapshot
        # rules (ADR 0110).
        history = json.loads(session["messages"]) if session else []
        mode = task.get("mode") or "task"
        if mode == "compact":
            return await self._compact_session(task, emit, settings, session, history, schemas, list(handlers),
                                               images)
        mcp_catalog = (ctx.mcp_deferred or {}).get("catalog") or ""
        system = {"role": "system", "content": self.session_system_prompt(
            session, mode, task["cwd"], list(handlers), turn_options(self.db, session, settings), task=task,
            mcp_catalog=mcp_catalog)}
        if scratch.WRITING_TOOLS.intersection(handlers):  # the prompt names it, so it must exist (ADR 0045)
            try:
                scratch.ensure(self.db.path)
            except OSError:
                pass  # the model finds out when it writes there, and can say so
        # A message typed by a person may start with /skill-name: that skill's instructions go along with it.
        content, named = (skills.attach(task["instruction"], task["cwd"], session_options(session),
                                         skills.system_off(self.db))
                          if mode == "chat" else (task["instruction"], []))
        if named:
            emit("skills_attached", {"skills": [{"name": s["name"], "path": s["path"]} for s in named]})
        user: dict = {"role": "user", "content": content}
        # The images the message carries go with it as `_images`, expanded per
        # model when the turn is sent; a message with images is answered by
        # vision models only (ADR 0053).
        carried = [i for i in json.loads(task.get("attachments") or "[]") if isinstance(i, str)] if mode == "chat" else []
        if carried:
            user["_images"] = carried
        messages: list[dict] = [system, *history, user]
        tools_tokens = llm.estimate_tokens(json.dumps(schemas, ensure_ascii=False))
        box = [messages]  # the loop replaces the list on compaction; `finally` needs the latest
        over: dict = {}  # set by the loop once the turn is over its limit
        try:
            return await self._loop(task, emit, settings, box, system, schemas, handlers, tools_tokens, session,
                                    images, images.on and bool(carried), time_limit=time_limit, over=over,
                                    since=since, mcp_deferred=ctx.mcp_deferred)
        except TaskFailed as e:
            if over.get("reason"):  # the wrap-up call itself failed: still over the limit
                # Text written next to refused tool calls is all the conclusion there is.
                raise OverLimit(over.get("text", ""), f"{over['reason']} The wrap-up call failed: {e}") from None
            raise
        finally:
            if session:
                self.db.update_session(
                    session["id"], messages=json.dumps(close_open_tool_calls(box[0][1:]), ensure_ascii=False)
                )

    @staticmethod
    def _session_choice(task: dict, session: dict | None, settings: dict) -> dict:
        """What a chat turn talks with, from the session: either a pinned model
        (no automatic switching; the agent retries it alone) or an order mode
        for the regular automatic selection. `"order"` is None for tasks (they
        always use the automatic selection)."""
        if (task.get("mode") or "task") not in ("chat", "compact") or not session:
            return {"pinned": None, "order": None}
        if session["model_id"] and session["model_id"] > 0:
            return {"pinned": int(session["model_id"]), "order": None}
        # auto_order: NULL follows the system's model_sort_chat setting. "random"
        # is only ever set by the sentinel and integration settings: every turn
        # draws afresh (ADR 0033); a chat's random pins a model instead.
        saved = session["auto_order"]
        order = saved if saved in Scheduler.TASK_ORDERS else str(settings.get("model_sort_chat") or "high")
        return {"pinned": None, "order": order}

    def _pinned_model(self, model_id: int) -> dict | None:
        """The model a session pinned, when it still exists. A model deleted
        after being pinned is not the same choice: None back, the turn says so."""
        return self.db.get_model(model_id) if model_id and model_id > 0 else None

    async def _compact_session(self, task: dict, emit: Emit, settings: dict, session: dict | None,
                               history: list[dict], schemas: list[dict], tool_names: list[str],
                               images: Any = None) -> str:
        """Compaction asked for by the user: one turn that makes no step of
        its own and replaces the session's history by a progress summary. The
        task's instruction is what the user added for the summary, if anything.
        The history is written only once the summary exists, so a turn that
        fails or is cancelled leaves it as it was."""
        if not session or not history:
            raise TaskFailed("Nothing to compact: this session has no history yet.")
        choice = self._session_choice(task, session, settings)
        is_chat = True
        order = choice["order"] or str(settings.get("model_sort_chat") or "high")
        retry = {"used": 0}
        model = None
        pinned_id = choice["pinned"]
        if pinned_id:
            model = self._pinned_model(pinned_id)
            if model is None:
                raise TaskFailed("The model this session pinned no longer exists; pick another in the model picker.")
            if not self.scheduler.usable(model) or self.scheduler.full(model):
                if self.scheduler.full(model):
                    reason, until = "busy", 0
                elif model["cooldown_until"] > time.time():
                    reason, until = "cooldown", model["cooldown_until"]
                else:
                    reason, until = "disabled", 0
                emit("model_unavailable", {"model": model_label(model), "reason": reason, "cooldown_until": until})
                pinned_id = 0
                model = None
            else:
                emit("model_selected", {"model": model_label(model), "tier": model["tier"], "pinned": True})
        if model is None:
            model = self.scheduler.pick(int(session["last_model_id"] or 0), order=order)
        if model is None:
            raise TaskFailed("No model is available: none configured, or all are disabled or cooling down.")
        if not pinned_id:
            emit("model_selected", {"model": model_label(model), "tier": model["tier"]})
        stats = {"models": [model_label(model)], "rounds": 0, "tool_calls": 0,
                 "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "gen_ms": 0,
                 "context_tokens": 0, "context_window": model["context_window"]}
        self._save_stats(task["id"], stats)

        # What the next turn would send: the system prompt, the tool schemas, the history.
        sys_prompt = self.session_system_prompt(
            session, "chat", task["cwd"], tool_names, session_options(session), task=task)
        fixed = llm.estimate_tokens(sys_prompt) + llm.estimate_tokens(json.dumps(schemas, ensure_ascii=False))
        before = fixed + llm.estimate_message_tokens(history)
        full_msgs = [{"role": "system", "content": sys_prompt}, *history]
        summary, summarizer, cache_reused = await self._compact(
            full_msgs, model, settings, emit, stats, task["id"], choice["pinned"], retry,
            reason=COMPACTION_REASON_MANUAL, focus=task["instruction"],
            order=order, images=images, schemas=schemas, used_tokens=before)
        if not summary.strip():
            raise TaskFailed("The model returned an empty summary, so the history was left as it was.")
        messages = [{"role": "user", "content": COMPACTION_RESUME.format(summary=summary)},
                    {"role": "assistant", "content": COMPACTION_ACK}]
        after = fixed + llm.estimate_message_tokens(messages)
        if after >= before:
            raise TaskFailed(f"The history is already short ({before} tokens): a summary would not be "
                             "smaller, so it was left as it was.")
        self.db.update_session(session["id"], messages=json.dumps(messages, ensure_ascii=False))
        self._save_loaded_mcp_tools(session, [])
        self.refresh_session_prompt(session, "chat", tool_names)  # the history swap broke the cache anyway (ADR 0110)
        label = model_label(summarizer)
        if label not in stats["models"]:
            stats["models"].append(label)
        stats.update(rounds=1, context_tokens=after, context_window=summarizer["context_window"])
        self._save_stats(task["id"], stats)
        emit("compaction", {"model": label, "before_tokens": before, "after_tokens": after,
                            "summary": summary, "manual": True,
                            **({"cache_reused": True} if cache_reused else {})})
        return summary

    async def _loop(self, task: dict, emit: Emit, settings: dict, box: list, system: dict,
                    schemas: list[dict], handlers: dict, tools_tokens: int, session: dict | None,
                    images: Any = None, vision: bool = False, time_limit: float = 0,
                    over: dict | None = None, since: float | None = None,
                    mcp_deferred: dict[str, Any] | None = None) -> str:
        """`vision`: the message carries images, so every model of this turn
        is a vision model — the first one, failover, a busy model's stand-in,
        the compaction summarizer, retries (ADR 0053).

        `time_limit` is the turn's soft time limit; `over` receives the
        failure reason once the turn is over its steps or its time, so a
        failed wrap-up still ends over the limit (ADR 0103)."""
        messages: list[dict] = box[0]
        if over is None:
            over = {}
        if images is None:
            images = attachments.TurnImages(self.store, False, task.get("id"))

        # A delivered turn is timed from the moment it started to run (ADR
        # 0052), on the run clock (see `run`). Only a wait for a slot or a busy-model switch voids
        # a delivery now: a same-model retry is part of the wait the person
        # lived through and goes into the average once the turn succeeds. The
        # trace is watched in one place, so every such path is covered here.
        since = runclock.now() if since is None else since
        ran = lambda: runclock.now() - since  # seconds this turn has run
        clean = [True]
        shown = emit
        step_errors: dict[str, bool] = {}

        def emit(type_: str, data: dict) -> None:
            if voids_delivery(type_, data):
                clean[0] = False
            if type_ == "tool_result" and data.get("id"):
                step_errors[str(data["id"])] = bool(data.get("is_error"))
            shown(type_, data)

        # What this turn talks with, from the session (tasks always draw from
        # the automatic selection): either a pinned model — no failover, no
        # compaction-driven model change, the agent retries it alone — or an order mode that steers
        # the regular tier selection. A chat turn also stays on the model the
        # previous turn used, within the tier being drawn from, to keep the
        # prompt cache warm.
        choice = self._session_choice(task, session, settings)
        pinned_id = choice["pinned"]
        chat_session = session if (task.get("mode") or "task") == "chat" else None
        last_id = int(chat_session["last_model_id"] or 0) if chat_session else 0
        is_chat = (task.get("mode") or "task") in ("chat", "compact")
        order = choice["order"] or str(settings.get("model_sort_chat" if is_chat else "model_sort_task")
                                        or ("high" if is_chat else "speed"))

        # Retries spent since the last successful call, for when every model has failed.
        retry = {"used": 0}
        model = None
        if pinned_id:
            model = self._pinned_model(pinned_id)
            if model is None:
                raise TaskFailed("The model this session pinned no longer exists; pick another in the model picker.")
            if vision and not model.get("vision"):
                raise TaskFailed(f"This message carries images, but the pinned model {model_label(model)} does not "
                                 "take images. Pin a model ticked to take images, or send the message without them.")
            if not self.scheduler.usable(model) or self.scheduler.full(model):
                if self.scheduler.full(model):
                    reason, until = "busy", 0
                elif model["cooldown_until"] > time.time():
                    reason, until = "cooldown", model["cooldown_until"]
                else:
                    reason, until = "disabled", 0
                emit("model_unavailable", {"model": model_label(model), "reason": reason, "cooldown_until": until})
                pinned_id = 0
                model = None
            else:
                emit("model_selected", {"model": model_label(model), "tier": model["tier"], "pinned": True})
        if model is None:
            model = self.scheduler.pick(last_id, order=order, vision=vision)
            if model is None:
                if vision:
                    raise TaskFailed("This message carries images, but no model that takes images is available: "
                                     "tick \"takes images\" on a model, or enable one.")
                raise TaskFailed("No model is available: none configured, or all are disabled or cooling down.")
            emit("model_selected", {"model": model_label(model), "tier": model["tier"]})
        images.model = model
        if chat_session:  # the model in use when the person spoke: the global "last used" (ADR 0027)
            self.db.set_setting("last_chat_model_id", model["id"])
        stats = {"models": [model_label(model)], "rounds": 0, "tool_calls": 0,
                 "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "gen_ms": 0,
                 "context_tokens": 0, "context_window": model["context_window"]}
        self._save_stats(task["id"], stats)

        # Context accounting: `base_tokens` is what the provider reported for the
        # last call (or an estimate), covering messages[:base_index]; whatever
        # was appended since is estimated.
        base_tokens = llm.estimate_message_tokens(messages, images, images.sees(model)) + tools_tokens
        base_index = len(messages)
        just_compacted = False
        mode = task.get("mode") or "task"
        # The step limit: a conversation may carry its own max_steps in its
        # switches (None = the system default of its mode applies).
        session_limit = session_options(session).get("max_steps") if session and session["source"] == "chat" else None
        # A session limit of 0 lifts the cap; otherwise None or 0 falls back to
        # the system default for the mode.
        limit_steps = int(session_limit) if isinstance(session_limit, int) and session_limit > 0 or session_limit == 0 else int(settings["max_steps_chat" if mode == "chat" else "max_steps_task"] or 0)
        concluding = False
        wrap_up_asks = 0  # wrap-up calls answered with tool calls only (ADR 0103)
        wrap_up_prompt = ""  # the message that told the model to stop, once over the limit
        wrap_up_text = ""  # text a wrap-up call wrote next to tool calls, kept in case the next one writes none
        timed = bool(time_limit and time_limit > 0)
        # Where this turn escalates or compacts, fixed for the turn (ADR 0059).
        threshold = compaction_threshold(session, mode, settings)

        soft_trimmed_at_len = 0
        loop_detector = LoopDetector()

        def switch(new: dict) -> None:
            nonlocal model
            model = new
            images.model = new
            if model_label(new) not in stats["models"]:
                stats["models"].append(model_label(new))
                self._save_stats(task["id"], stats)

        while True:
            used = base_tokens + llm.estimate_message_tokens(messages[base_index:], images, images.sees(model))
            limit = model["context_window"] * threshold
            soft_thresh = float(settings.get("soft_trim_threshold") or 0)
            if (0 < soft_thresh < threshold and not just_compacted
                    and used >= model["context_window"] * soft_thresh
                    and len(messages) >= soft_trimmed_at_len + SOFT_TRIM_KEEP_RECENT):
                trimmed_msgs, trimmed_count = soft_trim_messages(messages)
                if trimmed_count:
                    after_est = llm.estimate_message_tokens(trimmed_msgs, images, images.sees(model)) + tools_tokens
                    if after_est + SOFT_TRIM_MIN_SAVED_TOKENS <= used:
                        messages = trimmed_msgs
                        box[0] = messages
                        base_tokens = after_est
                        base_index = len(messages)
                        soft_trimmed_at_len = len(messages)
                        emit("soft_trim", {"trimmed_count": trimmed_count,
                                           "before_tokens": used, "after_tokens": after_est})
                        used = after_est
            if used >= limit and not just_compacted:
                # No escalation: automatic turns compact in place with the
                # current model, the same as pinned turns (ADR 0102). A dedicated
                # summary_model_id runs only the summary call without switching
                # the main conversation onto it.
                summary, summarizer, cache_reused = await self._compact(
                    messages, model, settings, emit, stats, task["id"],
                    pinned_id, retry, order=order, images=images,
                    vision=vision, schemas=schemas, used_tokens=used)
                dedicated_id = int(settings.get("summary_model_id") or 0)
                if not (dedicated_id and summarizer["id"] == dedicated_id and model["id"] != dedicated_id):
                    switch(summarizer)
                # The history swap breaks the prompt cache anyway, so the system
                # prompt is refreshed around the newest configuration (ADR 0110),
                # and any lazily loaded MCP schemas are cleared to keep the fresh
                # post-compaction context lean.
                if mcp_deferred and mcp_deferred.get("loaded"):
                    drop = set(mcp_deferred["loaded"])
                    for name in drop:
                        handlers.pop(name, None)
                    schemas = [s for s in schemas if (s.get("function") or {}).get("name") not in drop]
                    mcp_deferred["loaded"].clear()
                    mcp_deferred["dirty"] = False
                    self._save_loaded_mcp_tools(session, [])
                    tools_tokens = llm.estimate_tokens(json.dumps(schemas, ensure_ascii=False))
                mcp_catalog = (mcp_deferred or {}).get("catalog") or ""
                system = {"role": "system", "content": self.session_system_prompt(
                    session, mode, task["cwd"], list(handlers), turn_options(self.db, session, settings),
                    task=task, refresh=True, mcp_catalog=mcp_catalog)}
                messages = [system, {"role": "user", "content": COMPACTION_RESUME.format(summary=summary)}]
                if wrap_up_prompt:  # compacted while wrapping up: the summary must not drop the order to stop
                    messages.append({"role": "user", "content": wrap_up_prompt})
                box[0] = messages
                base_tokens = llm.estimate_message_tokens(messages, images, images.sees(model)) + tools_tokens
                base_index = len(messages)
                soft_trimmed_at_len = 0
                loop_detector = LoopDetector()
                just_compacted = True
                emit("compaction", {"model": model_label(summarizer), "before_tokens": used,
                                    "after_tokens": base_tokens, "summary": summary,
                                    **({"cache_reused": True} if cache_reused else {})})
                continue
            just_compacted = False

            # Over the limit (ADR 0103): after `limit_steps` model calls, or once
            # the time limit has passed (the step in progress has finished by
            # now), one message is appended that tells the model to stop and
            # conclude. Nothing before it changes - system prompt, tools,
            # tool_choice, history - so the provider's prompt cache still holds.
            if not concluding:
                kind = ("steps" if limit_steps and stats["rounds"] >= limit_steps
                        else "time" if timed and ran() >= time_limit else "")
                if kind:
                    concluding = True
                    limit_of = limit_steps if kind == "steps" else time_limit
                    over["reason"] = over_limit_reason(kind, limit_of)
                    over["kind"] = kind
                    if kind == "time":
                        # Timed from the start up to here, like the cut-off it replaces (ADR 0100).
                        self.log_timeout_delivery(task["id"], ran())
                    reason = OVER_LIMIT_REASONS[kind].format(limit=limit_of)
                    wrap_up_prompt = OVER_LIMIT_PROMPT.format(reason=reason)
                    messages.append({"role": "user", "content": wrap_up_prompt})
                    emit("over_limit", {"kind": kind, "limit": limit_of})

            started = time.monotonic()
            # Per-model concurrency: a call never starts on a model at its
            # limit. The task leaves it at once for a model with a free slot —
            # nothing failed, so no cooldown — and waits in place only when no
            # model has a slot left; the task's time limit still applies.
            slot_model = await self._take_call_slot(model, emit, pinned_id, order=order, vision=vision)
            if slot_model is not model:
                switch(slot_model)
                continue  # re-check the context against the new model's window
            call_model = model
            first_to, idle_to = llm.model_timeouts(call_model, settings)
            try:
                resp = await llm.chat(
                    call_model, messages, schemas, idle_timeout=idle_to,
                    first_token_timeout=first_to,
                    client=self.http,
                    session_id=task.get("session_id") or task["id"],
                    on_delta=lambda kind, text: emit("delta", {"kind": kind, "text": text}),
                    images=images,
                )
            except llm.LLMError as e:
                emit("delta", {"kind": "reset", "text": ""})  # drop whatever was streamed from the failed call
                if pinned_id:  # no failover on a pinned model: retry it alone
                    model = await self._retry_pinned(call_model, str(e), emit, retry, timeout=e.timeout,
                                                     status=e.status, retry_after=e.retry_after)
                    if model is None:
                        calls = int(self.db.get_setting("pinned_model_retries") or 0) + 1
                        raise TaskFailed(f"The pinned model {model_label(call_model)} failed {calls} times; "
                                         f"this turn stopped. Last error: {e}")
                    continue
                needed = math.ceil(used / threshold) if used and threshold > 0 else 0
                model = await self._fail_over(model, str(e), emit, retry, order=order, vision=vision,
                                              timeout=e.timeout, context_needed=needed, status=e.status,
                                              retry_after=e.retry_after)
                switch(model)
                continue
            finally:
                self.scheduler.release(call_model)
            self._call_succeeded(call_model, retry)
            if chat_session and call_model["id"] != last_id:  # what the next turn stays on
                last_id = call_model["id"]
                self.db.update_session(chat_session["id"], last_model_id=last_id)
            # Round-start switches (failover, busy-swap, compaction) are not what
            # was in use when the person spoke; the record from round start stands.
            # (ADR 0027)
            try:
                self.db.log_model_usage(
                    time.time(), task.get("id"),
                    (session or {}).get("id") if session else None,
                    model_label(call_model),
                    int((resp.get("usage") or {}).get("prompt_tokens") or 0),
                    int((resp.get("timing") or {}).get("out_tokens") or 0),
                    gen_ms=float((resp.get("timing") or {}).get("gen_ms") or 0),
                    cached_tokens=cached_tokens(resp.get("usage")),
                    response_id=resp.get("id") or "",
                )
            except Exception:
                pass

            msg = resp["message"]
            usage = resp["usage"] or {}
            if concluding and wrap_up_asks:
                # Asked again and still only calling tools: those calls are dropped.
                msg.pop("tool_calls", None)
            no_conclusion = concluding and not msg.get("tool_calls") and not (msg.get("content") or "").strip()
            if no_conclusion:
                # The history needs some text here; the turn has no conclusion all the same.
                msg["content"] = "(Over the limit. The model did not write a conclusion; see the trace.)"
            messages.append(msg)
            timing = resp["timing"]
            stats["rounds"] += 1
            stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["cached_tokens"] += cached_tokens(usage)
            stats["completion_tokens"] += timing["out_tokens"]
            stats["gen_ms"] += timing["gen_ms"]
            calls = msg.get("tool_calls") or []
            if not concluding:  # a wrap-up's tool calls are never run
                stats["tool_calls"] += len(calls)
            self._save_stats(task["id"], stats)
            if usage.get("prompt_tokens"):
                base_tokens = int(usage["prompt_tokens"]) + int(usage.get("completion_tokens") or 0)
            else:
                base_tokens = llm.estimate_message_tokens(messages, images, images.sees(model)) + tools_tokens
            base_index = len(messages)
            # How full the context is after this call, against the window of the model that made it.
            stats["context_tokens"], stats["context_window"] = base_tokens, model["context_window"]
            self._save_stats(task["id"], stats)

            emit("llm_call", {
                "model": model_label(model),
                "effort": effort_label(model),
                "content": msg.get("content") or "",
                "reasoning": msg.get("reasoning_content") or "",
                "tool_calls": [
                    {"id": c["id"], "name": c["function"]["name"], "arguments": c["function"]["arguments"]}
                    for c in calls
                ],
                "usage": usage,
                "finish_reason": resp["finish_reason"],
                "ttft_ms": timing["ttft_ms"], "gen_ms": timing["gen_ms"], "out_tokens": timing["out_tokens"],
                "tokens_per_s": timing["tokens_per_s"], "speed_estimated": timing["estimated"],
                "context_tokens": base_tokens, "context_window": model["context_window"],
                "duration_ms": int((time.monotonic() - started) * 1000),
            })

            if concluding:
                if calls:
                    # The model still wants tools: none is run. Each call gets an
                    # answer saying so, and the model is asked once more with the
                    # same prefix (ADR 0103).
                    wrap_up_asks += 1
                    wrap_up_text = (msg.get("content") or "").strip() or wrap_up_text
                    over["text"] = wrap_up_text
                    for c in calls:
                        emit("tool_result", {"id": c["id"], "name": c["function"]["name"],
                                             "output": OVER_LIMIT_NOT_RUN, "is_error": True, "duration_ms": 0})
                        messages.append({"role": "tool", "tool_call_id": c["id"], "content": OVER_LIMIT_NOT_RUN})
                    continue
                if over.get("kind") == "steps" and clean[0]:
                    self._log_delivery(task, session, stats, ran() * 1000)
                if no_conclusion:
                    if wrap_up_text:  # what it wrote alongside the tool calls it was refused
                        raise OverLimit(wrap_up_text, over["reason"])
                    raise OverLimit("", f"{over['reason']} The model did not write a conclusion.")
                raise OverLimit(msg.get("content") or "", over["reason"])

            if not calls:
                if clean[0]:
                    self._log_delivery(task, session, stats, ran() * 1000)
                return msg.get("content") or ""

            # What the model saw in this call, so view_image does not send it again (ADR 0053).
            images.visible = ({i for m in messages for i in (m.get("_images") or [])}
                              if images.sees(model) else set())
            step_errors.clear()
            results = await asyncio.gather(*(self._run_call(c, handlers, emit, images) for c in calls))
            for call, (text, image_ids) in zip(calls, results):
                result = {"role": "tool", "tool_call_id": call["id"], "content": text}
                if image_ids:
                    result["_images"] = image_ids  # expanded per model when sent (ADR 0053)
                messages.append(result)
            # Loop detection: nudge the model if it is repeating identical calls
            # or hitting consecutive errors without progress.
            loop_info = loop_detector.record([
                (c["function"]["name"], c["function"].get("arguments") or "", step_errors.get(c["id"], False))
                for c in calls
            ])
            if loop_info:
                emit("loop_warning", loop_info)
                messages.append({"role": "user", "content": _loop_warning_message(loop_info)})
            # If load_mcp_tools activated new deferred MCP schemas this step, append
            # them in deterministic order so earlier schemas stay cache-stable.
            if mcp_deferred and mcp_deferred.get("dirty"):
                available_mcp = mcp_deferred["available"]
                added = False
                for name in mcp_deferred["loaded"]:
                    if name not in handlers and name in available_mcp:
                        schema, fn = available_mcp[name]
                        handlers[name] = fn
                        schemas.append(schema)
                        added = True
                mcp_deferred["dirty"] = False
                if added:
                    tools_tokens = llm.estimate_tokens(json.dumps(schemas, ensure_ascii=False))

    # -- model changes -------------------------------------------------------
    def log_delivery(self, task: dict, session: dict | None, models: list[str], tool_calls: int, ms: float,
                     *, timeout: bool = False) -> None:
        """One delivered turn goes into the delivery flow with its wall-clock time
        (ADR 0052, 0100). The caller has already left out a turn that waited for
        a slot or switched to a busy model; a same-model retry after a failed
        call is included in the elapsed time. Here go the rest of the rules: a
        turn that switched models along the way - failover, cooldown, a busy
        swap, the compaction summarizer - is left out, its time cannot be
        pinned on one model; so is a direct answer with no tool call, which is
        quick by nature and would crown the model that never works. A turn that
        ran out of time needs no tool call: the wait is what it records, and it
        may have no final answer at all (ADR 0100). A step-limit conclusion
        still delivered; manual compaction is no conversation turn and never
        reaches here. A standalone task names no session (ADR 0050)."""
        if ((task.get("mode") or "task") == "compact" or len(models) != 1 or ms <= 0
                or (not timeout and not tool_calls)):
            return
        try:
            self.db.log_model_delivery(
                time.time(), task["id"], (session or {}).get("id") if session else None,
                models[0], int(tool_calls or 0), ms,
            )
        except Exception:
            pass

    def log_timeout_delivery(self, task_id: str, ran_s: float | None = None) -> None:
        """A turn that ran out of time goes into the delivery flow too, with the
        whole wait from `started_at` up to now and no final answer needed (ADR
        0100). It still needs one model to pin the time on, no switch, and
        nothing that voids a delivery - a wait, a retry, a call that failed for
        another reason. Everything is read from the turn's own record: the task
        row for the models, the stored trace for the rest.

        Called when a turn passes its time limit and starts to wrap up (ADR
        0103), when it is stopped hard after that, and when the last model
        timing out makes it give up. `ran_s` is how long it ran on the run
        clock (runclock); without it, the wall-clock time since it started."""
        task = self.db.get_task(task_id)
        if task is None or (task.get("mode") or "task") == "compact":
            return
        model = exchange_model(task.get("models"))
        begun = float(task.get("started_at") or 0)
        if model is None or begun <= 0 or self.db.turn_voids_timeout_delivery(task_id):
            return
        self.log_delivery(task, self.db.get_session(task["session_id"]), [model],
                          int(task.get("tool_calls") or 0),
                          (ran_s if ran_s is not None else time.time() - begun) * 1000, timeout=True)

    def _log_delivery(self, task: dict, session: dict | None, stats: dict, ms: float) -> None:
        """The turn answered: its time goes into the flow if nothing voided it
        (see `log_delivery` for which turns count)."""
        self.log_delivery(task, session, stats["models"], int(stats["tool_calls"]), ms)

    async def _take_call_slot(self, model: dict, emit: Emit, pinned_id: int = 0, order: str | None = None,
                              vision: bool = False) -> dict:
        """Reserve a concurrency slot for one model call.

        Returns the model the call should use: the same one, with its slot
        counted; or, when it is at its concurrency limit, another model with a
        free slot (nothing failed, so no cooldown). Only when no model has a
        slot left does it wait for one on the original model and return that.
        A pinned session never switches away here: its model is the only one,
        so a full one is waited for in place.
        """
        if self.scheduler.take(model):
            return model
        if pinned_id:
            emit("model_wait", {"model": model_label(model), "limit": self.scheduler.limit(model)})
            await self.scheduler.wait_slot(model)
            return model
        free = self.scheduler.pick_free(order=order, vision=vision)
        if free is not None and free["id"] != model["id"]:
            emit("model_busy", {"from": model_label(model), "to": model_label(free)})
            return free
        emit("model_wait", {"model": model_label(model), "limit": self.scheduler.limit(model)})
        await self.scheduler.wait_slot(model)
        return model

    async def _retry_pinned(self, model: dict, error: str, emit: Emit, retry: dict,
                            timeout: bool = False, status: int | None = None,
                            retry_after: float | None = None) -> dict | None:
        """A pinned model's call failed: retry it alone, as many times as the
        setting says. No failover, and no cooldown while retries remain — the
        choice is the session's. Only when a 4xx/5xx ends the run of retries does
        the model cool down, so a broken configuration is not offered to the
        next turn (ADR 0102 revision, 2026-12-01).
        Returns the model to call again, or None when the retries ran out."""
        limit = int(self.db.get_setting("pinned_model_retries") or 0)
        attempt = retry.get("pinned_used", 0) + 1
        retry["pinned_used"] = attempt
        out_of_retries = attempt > limit
        until = 0.0
        if out_of_retries and non_retryable(status):
            until = self.scheduler.mark_failed(model["id"], error, status=status, retry_after=retry_after)
        emit("model_failed", {"model": model_label(model), "error": error, "cooldown_until": until,
                              "timeout": timeout, "status": status or 0})
        if out_of_retries:
            return None
        wait_s = RETRY_DELAY_S * attempt
        emit("retry", {"model": model_label(model), "attempt": attempt, "max": limit,
                       "wait_s": wait_s})
        await asyncio.sleep(wait_s)
        return model

    async def _fail_over(self, model: dict, error: str, emit: Emit,
                         retry: dict | None = None, order: str | None = None, vision: bool = False,
                         timeout: bool = False, context_needed: int = 0,
                         compacting: bool = False, status: int | None = None,
                         retry_after: float | None = None) -> dict:
        """An automatic call failed. A 4xx/5xx rotates at once with tiered cooldown
        (400/422 skips global cooldown and only excludes the model for this turn;
        429/5xx uses short exponential backoff; 401/403 uses full cooldown). Any
        other failure retries the same model after a short wait up to `auto_model_retries`."""
        retry = retry if retry is not None else {}
        failures = retry.setdefault("failures", {})
        rotated = retry.setdefault("rotated", set())
        skipped_turn = retry.setdefault("skipped_turn", set())
        retries = int(self.db.get_setting("auto_model_retries") or 1)
        failures_before_cooldown = retries + 1
        n = failures.get(model["id"], 0) + 1
        failures[model["id"]] = n
        fatal = non_retryable(status)
        until = 0.0
        if fatal or n >= failures_before_cooldown:
            until = self.scheduler.mark_failed(model["id"], error, status=status, retry_after=retry_after)
        emit("model_failed", {"model": model_label(model), "error": error,
                              "cooldown_until": until, "timeout": timeout, "status": status or 0})
        if not fatal and n < failures_before_cooldown:
            emit("retry", {"model": model_label(model), "attempt": n,
                           "max": retries, "wait_s": RETRY_DELAY_S})
            await asyncio.sleep(RETRY_DELAY_S)
            return model
        skipped_turn.add(model["id"])
        limit = max(1, int(self.db.get_setting("auto_failover_models") or 5))
        needed = 0 if compacting else context_needed
        nxt = self.scheduler.pick(order=order, vision=vision, context_needed=needed,
                                  exclude_ids=rotated | skipped_turn)
        if nxt is None or 1 + len(rotated) >= limit:
            raise TaskFailed(
                f"No further model is available for this turn ({1 + len(rotated)}/{limit} tried). "
                f"Last error from {model_label(model)}: {error}")
        rotated.add(nxt["id"])
        emit("failover", {"from": model_label(model), "to": model_label(nxt)})
        return nxt

    def _call_succeeded(self, model: dict, retry: dict) -> None:
        """A call went through: this model's failure count starts over, and a
        model retried while cooling becomes usable again for every task."""
        retry["used"] = 0
        retry.pop("pinned_used", None)
        retry.setdefault("failures", {})[model["id"]] = 0
        self.scheduler.record_success(model["id"])
        if model["cooldown_until"] > time.time():
            self.scheduler.clear_cooldown(model["id"])

    def _summary_model(self, settings: dict) -> dict | None:
        """Optional dedicated low-cost model for compaction and conclusions."""
        mid = int(settings.get("summary_model_id") or 0)
        if mid <= 0:
            return None
        candidate = self.db.get_model(mid)
        if candidate is not None and self.scheduler.usable(candidate):
            return candidate
        return None

    async def _compact(self, messages: list[dict], model: dict, settings: dict, emit: Emit,
                       stats: dict, task_id: str, pinned_id: int = 0,
                       retry: dict | None = None, reason: str = COMPACTION_REASON_FULL,
                       focus: str = "", order: str | None = None, images: Any = None,
                       vision: bool = False, schemas: list[dict] | None = None,
                       used_tokens: int = 0) -> tuple[str, dict, bool]:
        """Have a model write the progress summary. Returns (summary, model that wrote it, cache_reused).
        `focus` is what the user asked the summary to pay attention to, for a manual compaction."""
        max_tokens = int(settings["summary_max_tokens"])
        prompt = COMPACTION_PROMPT.format(max_tokens=max_tokens, reason=reason)
        if focus.strip():
            prompt += COMPACTION_FOCUS.format(focus=focus.strip())

        original_model = model
        dedicated = self._summary_model(settings)
        use_dedicated = dedicated is not None and dedicated["id"] != model["id"]
        if use_dedicated:
            model = dedicated
            compact_pinned = 0
        else:
            compact_pinned = pinned_id

        # Cache-preserving prefix compaction: when summarizing on the same live model
        # that warmed the conversation's prefix cache and the window has headroom for
        # prompt + summary output, append the compaction instruction to the existing
        # message prefix with the same tool schemas so the provider hits its prefix cache.
        prompt_overhead = llm.estimate_tokens(prompt) + 64
        can_try_prefix = (
            bool(settings.get("compaction_cache_reuse", True))
            and not use_dedicated
            and bool(messages)
            and messages[0].get("role") == "system"
        )
        prefix_tried = False

        while True:
            trying_prefix = (
                can_try_prefix
                and not prefix_tried
                and model["id"] == original_model["id"]
            )
            if trying_prefix:
                in_est = used_tokens or (
                    llm.estimate_message_tokens(messages, images, images.sees(model) if images else False)
                    + llm.estimate_tokens(json.dumps(schemas or [], ensure_ascii=False))
                )
                if in_est + max_tokens + prompt_overhead > int(model["context_window"] * 0.95):
                    trying_prefix = False
                    prefix_tried = True

            if trying_prefix:
                prefix_tried = True
                request = [*close_open_tool_calls(messages), {"role": "user", "content": prompt}]
                req_tools = schemas or None
                req_images = images
            else:
                budget = int(model["context_window"] * 0.9) - max_tokens - llm.estimate_tokens(prompt) - 200
                transcript = ""
                for cap in (None, 8000, 2000, 500, 120):
                    transcript = render_transcript(messages, cap)
                    if llm.estimate_tokens(transcript) <= budget:
                        break
                else:
                    keep = max(2000, budget * 2)  # last resort: keep the head and the tail
                    transcript = transcript[: keep // 2] + "\n[... omitted ...]\n" + transcript[-keep // 2:]
                request = [
                    {"role": "system", "content": "You write progress summaries of agent work logs."},
                    {"role": "user", "content": f"<work_log>\n{transcript}\n</work_log>\n\n{prompt}"},
                ]
                req_tools = None
                req_images = None

            # Same concurrency rule as the main loop: switch away from a full
            # model, wait only when nothing has a slot left.
            slot_model = await self._take_call_slot(model, emit, compact_pinned, order=order,
                                                    vision=False if use_dedicated else vision)
            if slot_model is not model:
                model = slot_model
                use_dedicated = False
                continue
            call_model = model
            first_to, idle_to = llm.model_timeouts(call_model, settings)
            try:
                resp = await llm.chat(call_model, request, req_tools, idle_timeout=idle_to,
                                      first_token_timeout=first_to,
                                      max_tokens=max_tokens, client=self.http,
                                      session_id=(self.db.get_task(task_id) or {}).get("session_id") or task_id,
                                      images=req_images)
            except llm.LLMError as e:
                if trying_prefix and e.status in (400, 422):
                    # Prefix compaction exceeded provider window or schema constraint:
                    # fall back cleanly to truncated <work_log> transcript without cooling down.
                    continue
                if use_dedicated:
                    # Dedicated summary model failed: fall back to the main model before failover.
                    use_dedicated = False
                    model = original_model
                    compact_pinned = pinned_id
                    continue
                if compact_pinned:  # a pinned model is retried alone, like the main loop
                    nxt = await self._retry_pinned(call_model, str(e), emit, retry or {}, timeout=e.timeout,
                                                   status=e.status, retry_after=e.retry_after)
                    if nxt is None:
                        calls = int(self.db.get_setting("pinned_model_retries") or 0) + 1
                        raise TaskFailed(f"The pinned model {model_label(call_model)} failed {calls} times; "
                                         f"the summary was not written. Last error: {e}")
                    continue
                # Compaction's rotation skips cooling models but not models that
                # look too small for the current context: shrinking it is the
                # whole point of this step (ADR 0102).
                model = await self._fail_over(model, str(e), emit, retry, order=order, vision=vision,
                                              timeout=e.timeout, compacting=True, status=e.status,
                                              retry_after=e.retry_after)
                continue
            finally:
                self.scheduler.release(call_model)
            if retry is not None:
                self._call_succeeded(call_model, retry)
            try:
                self.db.log_model_usage(
                    time.time(), task_id, None, model_label(call_model),
                    int((resp.get("usage") or {}).get("prompt_tokens") or 0),
                    int((resp.get("timing") or {}).get("out_tokens") or 0),
                    gen_ms=float((resp.get("timing") or {}).get("gen_ms") or 0),
                    cached_tokens=cached_tokens(resp.get("usage")),
                    response_id=resp.get("id") or "",
                )
            except Exception:
                pass
            usage = resp["usage"] or {}
            stats["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["cached_tokens"] += cached_tokens(usage)
            stats["completion_tokens"] += resp["timing"]["out_tokens"]
            stats["gen_ms"] += resp["timing"]["gen_ms"]
            self._save_stats(task_id, stats)
            summary = (resp["message"].get("content") or "").strip()
            if trying_prefix and not summary:
                # Model answered with tool calls only despite the instruction: fall back to no-tool transcript.
                continue
            over = llm.estimate_tokens(summary) / max_tokens
            if over > 1:
                summary = summary[: int(len(summary) / over)]
            return summary, call_model, trying_prefix

    async def one_shot(self, task: dict, emit: Emit, prompt: str, *, start_label: str = "",
                       max_switches: int = 2, deadline_s: float,
                       max_tokens: int = 2000) -> str:
        """Generate a conclusion with one tool-free model call.

        Uses the configured dedicated `summary_model_id` when set and usable,
        otherwise falls back to the model the ended AgentTask used (ADR 0101).
        """
        settings = load_settings(self.db)
        order = str(settings.get("model_sort_task") or "speed")
        model = self._summary_model(settings)
        if model is None:
            by_label = {model_label(m): m for m in self.db.list_models()}
            model = by_label.get(start_label) if start_label else None
            if model is not None and not self.scheduler.usable(model):
                model = None
        if model is None:
            model = self.scheduler.pick(order=order)
            if model is None:
                raise TaskFailed("No model is available to generate the conclusion.")
        retry = {"used": 0}
        switches = 0
        first = min(float(settings["first_token_timeout_s"] or 60), 15.0)
        idle = min(float(settings["idle_timeout_s"] or 20), 10.0)

        async def call() -> str:
            nonlocal model, switches
            while True:
                slot_model = await self._take_call_slot(model, emit, 0, order=order)
                if slot_model is not model:
                    model = slot_model
                    continue
                call_model = model
                try:
                    resp = await llm.chat(
                        call_model,
                        [{"role": "system", "content": "You write reports about ended AgentTasks."},
                         {"role": "user", "content": prompt}],
                        None, idle_timeout=idle, first_token_timeout=first,
                        max_tokens=max_tokens, client=self.http,
                        session_id=(self.db.get_task(task["id"]) or {}).get("session_id") or task["id"])
                except llm.LLMError as e:
                    if switches >= max_switches:
                        raise TaskFailed(f"Summary failed after {switches} switches: {e}") from None
                    switches += 1
                    model = await self._fail_over(call_model, str(e), emit, retry, order=order, timeout=e.timeout,
                                                  status=e.status, retry_after=e.retry_after)
                    continue
                finally:
                    self.scheduler.release(call_model)
                if retry is not None:
                    self._call_succeeded(call_model, retry)
                try:
                    self.db.log_model_usage(
                        time.time(), task["id"], None, model_label(call_model),
                        int((resp.get("usage") or {}).get("prompt_tokens") or 0),
                        int((resp.get("timing") or {}).get("out_tokens") or 0),
                        gen_ms=float((resp.get("timing") or {}).get("gen_ms") or 0),
                        cached_tokens=cached_tokens(resp.get("usage")), response_id=resp.get("id") or "")
                except Exception:
                    pass
                return (resp["message"].get("content") or "").strip()

        return await asyncio.wait_for(call(), deadline_s)

    # -- tools ---------------------------------------------------------------
    @staticmethod
    async def _run_builtin(tool, args: dict, ctx: ToolContext) -> tuple:
        try:
            out = await tool.handler(args, ctx)
            if isinstance(out, ToolResult):  # a tool that hands back images (ADR 0053)
                return out.text, False, list(out.images)
            return out, False
        except ToolError as e:
            return str(e), True
        except KeyError as e:
            return f"Missing required parameter: {e.args[0]}", True

    async def _run_call(self, call: dict, handlers: dict, emit: Emit, images: Any = None) -> tuple[str, list[str]]:
        """Run one tool call. Returns its text and the ids of the images it
        came with (ADR 0053): ids a built-in tool hands back, or the images an
        MCP tool returned, kept by the turn's image switch."""
        name = call["function"]["name"]
        started = time.monotonic()
        is_error = True
        image_ids: list[str] = []
        try:
            raw = call["function"]["arguments"]
            try:
                args = json.loads(raw) if raw.strip() else {}
            except ValueError as e:
                text = (f"Invalid JSON in tool arguments: {e}. The call was not run; "
                        f"call the tool again with the arguments as one valid JSON object.")
            else:
                if not isinstance(args, dict):
                    text = "Tool arguments must be a JSON object."
                elif name not in handlers:
                    text = f"Unknown tool: {name}. Available tools: {', '.join(handlers)}"
                else:
                    out = await handlers[name](args)
                    text, is_error = out[0], out[1]
                    returned = out[2] if len(out) > 2 else []
                    if returned and isinstance(returned[0], tuple):  # raw images from an MCP tool
                        if images is None:
                            images = attachments.TurnImages(self.store, False)
                        image_ids, note = images.take_tool_images(returned)
                        if note:
                            text = f"{text}\n{note}" if text else note
                    else:
                        image_ids = [i for i in returned if isinstance(i, str)]
        except asyncio.CancelledError:
            raise
        except Exception as e:  # a bug in a tool must not kill the task
            text = f"Tool crashed: {type(e).__name__}: {e}"
        shown = []
        for image_id in image_ids:
            info = images.info(image_id) if images is not None else None
            shown.append({"id": image_id, "width": info["width"] if info else 0,
                          "height": info["height"] if info else 0})
        emit("tool_result", {
            "id": call["id"], "name": name, "output": text, "is_error": is_error,
            "duration_ms": int((time.monotonic() - started) * 1000),
            **({"images": shown} if shown else {}),
        })
        return text, image_ids

    def _save_stats(self, task_id: str, stats: dict) -> None:
        self.db.update_task(
            task_id, models=json.dumps(stats["models"], ensure_ascii=False), rounds=stats["rounds"],
            tool_calls=stats["tool_calls"], prompt_tokens=stats["prompt_tokens"],
            completion_tokens=stats["completion_tokens"], cached_tokens=stats["cached_tokens"],
            gen_ms=stats["gen_ms"], context_tokens=stats["context_tokens"], context_window=stats["context_window"],
        )
