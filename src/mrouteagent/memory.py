"""Memory (ADR 0054): long-term storage every session and every AgentTask
of this service shares, in one SQLite file next to `data.db`:

- the `memories` table holds memory entries — short facts worth keeping across
  sessions. Its schema is this module's; the model reaches it only through the
  memory tools (memory_search, write_memory, memory_delete), the panel through
  the API. Search runs on an FTS5 trigram index for words of three characters
  or more; a shorter word is looked for in the keywords alone — through a
  second, whole-word index (the ascii tokenizer) when the word is made of
  ASCII letters and digits, by scan otherwise.

- the `guidance` table holds the operation guidance entries (ADR 0110) —
  another kind of memory under the same switch: short standing instructions
  injected into the system prompt, newest first, not searched. The model adds
  them with write_guidance and has no delete or update: the list keeps the
  latest GUIDANCE_MAX_ENTRIES entries and an add that would overflow moves
  the entry with the smallest id into the memories as an archive entry
  (GUIDANCE_ARCHIVE_MARKER), so a change is a new entry and the old one
  ages out (the panel edits and deletes freely; nothing the overflow evicts
  is lost). `guidance_meta` keeps the
  whole list's last change, bumped on every write: a session compares its
  snapshot against it to decide when to pick up the new entries (ADR 0110).

The shared DB and its `shared_sql` tool are gone: no second file, no
model-built tables. Nothing here is backed up, and the file has no size limit.
"""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .db import run_schema
from .tools.base import Tool, ToolError

CONTENT_MAX = 2000  # characters of a memory entry's content
KEYWORDS_MAX = 200  # characters of its keywords
FOLDER_MAX = 200  # characters of a folder name
TRIGRAM_MIN = 3  # the trigram index matches no shorter word; those search the keywords alone
SEARCH_LIMIT_MAX = 50  # entries one memory_search call may return
GUIDANCE_MAX_ENTRIES = 20  # entries the guidance list holds at most (ADR 0110)
GUIDANCE_MAX_CHARS = 100  # characters of one guidance entry (ADR 0110)
# An entry evicted from the full guidance list is not lost: it migrates into
# the memories as a general archive entry with this marker and fixed keywords
# (ADR 0110), so memory_search still finds it. Panel deletes do not migrate.
GUIDANCE_ARCHIVE_MARKER = "【操作指引存档】"
GUIDANCE_ARCHIVE_KEYWORDS = "guidance 操作指引 存档"
BUSY_TIMEOUT_S = 5.0  # waiting for another writer's lock

MEMORY_SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  content TEXT NOT NULL,
  keywords TEXT NOT NULL,
  folder_name TEXT COLLATE NOCASE,
  session_id TEXT,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL,
  hit_count INTEGER NOT NULL DEFAULT 0,
  last_used_at REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS memories_updated ON memories(updated_at);
CREATE INDEX IF NOT EXISTS memories_folder ON memories(folder_name);
CREATE INDEX IF NOT EXISTS memories_session ON memories(session_id);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
  content, keywords, content='memories', content_rowid='id', tokenize='trigram'
);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_kw USING fts5(
  keywords, content='memories', content_rowid='id', tokenize='ascii'
);
-- recreated on every start so a database from before the whole-word index
-- (or a later change to these bodies) is upgraded in place
DROP TRIGGER IF EXISTS memories_ai;
DROP TRIGGER IF EXISTS memories_ad;
DROP TRIGGER IF EXISTS memories_au;
CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, content, keywords) VALUES (new.id, new.content, new.keywords);
  INSERT INTO memories_kw(rowid, keywords) VALUES (new.id, new.keywords);
END;
CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content, keywords)
  VALUES ('delete', old.id, old.content, old.keywords);
  INSERT INTO memories_kw(memories_kw, rowid, keywords)
  VALUES ('delete', old.id, old.keywords);
END;
CREATE TRIGGER memories_au AFTER UPDATE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, content, keywords)
  VALUES ('delete', old.id, old.content, old.keywords);
  INSERT INTO memories_fts(rowid, content, keywords) VALUES (new.id, new.content, new.keywords);
  INSERT INTO memories_kw(memories_kw, rowid, keywords)
  VALUES ('delete', old.id, old.keywords);
  INSERT INTO memories_kw(rowid, keywords) VALUES (new.id, new.keywords);
END;
-- rebuilt from the content table whenever it is out of step with the
-- entries (a database from before this index, or rows written directly while
-- the service was down); SELECT rowid on an external-content table
-- reads the content table, not the index, so a diff is not possible and the
-- docsize shadow table's count is the check
INSERT INTO memories_kw(memories_kw) SELECT 'rebuild'
  WHERE (SELECT COUNT(*) FROM memories) <> (SELECT COUNT(*) FROM memories_kw_docsize);

-- the operation guidance entries (ADR 0110), listed by id everywhere
CREATE TABLE IF NOT EXISTS guidance (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  created_at REAL NOT NULL,
  updated_at REAL NOT NULL
);
-- the whole list's last change, bumped on every write; a session's snapshot
-- compares against it to decide when to pick up the new entries (ADR 0110)
CREATE TABLE IF NOT EXISTS guidance_meta (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  updated REAL NOT NULL DEFAULT 0
);
"""

ENTRY_COLUMNS = "id, content, keywords, folder_name, session_id, created_at, updated_at"


class MemoryInputError(ValueError):
    """Input the memory DB refuses; the message says why."""


# -- where the file lives ------------------------------------------------------------
def data_dir(db_path: str) -> Path:
    """The directory of `data.db`. An in-memory database (some tests) gets a
    directory of its own under the system temp directory."""
    if db_path and db_path != ":memory:":
        return Path(os.path.dirname(os.path.abspath(db_path)))
    return Path(tempfile.mkdtemp(prefix="mrouteagent-memory-"))


def _connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path), timeout=BUSY_TIMEOUT_S, isolation_level=None, check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


def _file_bytes(path: Path) -> int:
    """The file plus its write-ahead log, which holds recent writes until a checkpoint."""
    total = 0
    for p in (path, Path(str(path) + "-wal")):
        try:
            total += p.stat().st_size
        except OSError:
            pass
    return total


# -- entry fields -------------------------------------------------------------------
def folder_of(value: Any) -> str | None:
    """The folder name an entry is filed under: the last component of what was
    given, so a full path (an easy slip) still files the entry under its
    folder. None for a general entry."""
    text = str(value or "").strip().rstrip("/\\")
    text = re.split(r"[/\\]", text)[-1].strip() if text else ""
    if len(text) > FOLDER_MAX:
        raise MemoryInputError(f"folder_name is {len(text)} characters; at most {FOLDER_MAX} are allowed.")
    return text or None


_ASCII_WORD = re.compile(r"[A-Za-z0-9]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_QUERY_SPLIT = re.compile(r"[\s,，。、；;：:！？!?]+")
_MIXED_RUN = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_.-]+")
MAX_EXPANDED_WORDS = 12


def expand_query_words(query: str) -> list[str]:
    """Tokenize a memory search query with lightweight CJK unspaced fallback.

    - Standard space/punctuation-separated tokens stay intact (short tokens < 4
      chars are never expanded, preserving exact short-keyword semantics).
    - Long unspaced tokens containing CJK characters (>= 4 chars) are split on
      CJK/ASCII boundaries and expanded into overlapping 3-grams / 2-grams so
      queries like '用户部署架构偏好' or '部署Docker代理' match relevant entries.
    """
    raw_tokens = [w for w in _QUERY_SPLIT.split((query or "").strip()) if w]
    if not raw_tokens:
        return []
    out: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        if tok and tok not in seen and len(out) < MAX_EXPANDED_WORDS:
            seen.add(tok)
            out.append(tok)

    for tok in raw_tokens:
        add(tok)
        if len(tok) >= 4 and _CJK_RE.search(tok):
            for run in _MIXED_RUN.findall(tok):
                if run != tok:
                    add(run)
                if _CJK_RE.fullmatch(run) and len(run) >= 4:
                    # 3-grams hit the FTS5 trigram index directly; 2-grams hit keywords.
                    for n in (3, 2):
                        for i in range(len(run) - n + 1):
                            add(run[i:i + n])
                            if len(out) >= MAX_EXPANDED_WORDS:
                                break
                        if len(out) >= MAX_EXPANDED_WORDS:
                            break
    return out


def _like(word: str) -> str:
    """A LIKE pattern (with ESCAPE '\\') for `word` anywhere in the text."""
    return "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def word_condition(word: str) -> tuple[str, list]:
    """The SQL test (on an entry `m`, 1 when it holds) and its parameters for
    one search word. Three characters or more: the trigram index, content and
    keywords, as a substring. Shorter — the trigram index cannot match it —
    the keywords alone: a word of ASCII letters and digits as a whole word
    (AI is not in "said") — the whole-word index (the ascii tokenizer, which
    treats every non-alphanumeric byte as a separator, so AI助手 splits and
    case folds like the scan below does) hands over the candidates whose
    keywords hold a token starting with the word, and the same scan the older
    code ran confirms each of them; anything else as a substring of the
    keywords, scanned. All three ignore ASCII case."""
    if len(word) >= TRIGRAM_MIN:
        return ("m.id IN (SELECT rowid FROM memories_fts WHERE memories_fts MATCH ?)",
                ['"' + word.replace('"', '""') + '"'])
    if _ASCII_WORD.fullmatch(word):
        return ("m.id IN (SELECT rowid FROM memories_kw WHERE memories_kw MATCH ?) "
                "AND (' ' || lower(m.keywords) || ' ') GLOB ?",
                ['"' + word.lower() + '"*', f"*[^a-z0-9]{word.lower()}[^a-z0-9]*"])
    return ("m.keywords LIKE ? ESCAPE '\\'", [_like(word)])


def word_prefilter(word: str) -> tuple[str, list] | None:
    """A cheap superset of word_condition's test, as a WHERE conjunct an index
    can drive, so the per-row test only runs on candidate rows instead of the
    whole table. None when no index can narrow the word (a short word that is
    not ASCII letters and digits), in which case the caller must not narrow
    the scan at all: the prefilters are OR-ed together, and a missing branch
    would drop that word's hits."""
    if len(word) >= TRIGRAM_MIN:
        return word_condition(word)  # the test itself is the index lookup
    if _ASCII_WORD.fullmatch(word):
        return ("m.id IN (SELECT rowid FROM memories_kw WHERE memories_kw MATCH ?)",
                ['"' + word.lower() + '"*'])
    return None


# -- the store -------------------------------------------------------------------
class Memory:
    """The memory DB of one service (one data directory): its entries."""

    def __init__(self, db_path: str):
        base = data_dir(db_path)
        base.mkdir(parents=True, exist_ok=True)
        self.memory_path = base / "memory.db"
        self._lock = threading.RLock()
        self._conn = _connect(self.memory_path)
        self._conn.row_factory = sqlite3.Row
        # A database from the rules-rename detour (ADR 0110) keeps its tables
        # under the rules names: renamed back in place before the schema runs,
        # rows and ids intact.
        for old, new in (("rules", "guidance"), ("rules_meta", "guidance_meta")):
            has_old = self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                                         (old,)).fetchone()
            has_new = self._conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                                         (new,)).fetchone()
            if has_old and not has_new:
                self._conn.execute(f"ALTER TABLE {old} RENAME TO {new}")
        run_schema(self._conn, MEMORY_SCHEMA)  # its triggers are made again on every start
        mem_cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(memories)")}
        if mem_cols and "hit_count" not in mem_cols:
            self._conn.execute("ALTER TABLE memories ADD COLUMN hit_count INTEGER NOT NULL DEFAULT 0")
        if mem_cols and "last_used_at" not in mem_cols:
            self._conn.execute("ALTER TABLE memories ADD COLUMN last_used_at REAL NOT NULL DEFAULT 0")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def info(self) -> dict:
        return {"memory_db": {"path": str(self.memory_path), "bytes": _file_bytes(self.memory_path)}}

    # -- memory entries ------------------------------------------------------
    @staticmethod
    def _clean(content: Any = None, keywords: Any = None, folder_name: Any = None, *, partial: bool = False) -> dict:
        out: dict[str, Any] = {}
        if content is not None or not partial:
            text = str(content or "").strip()
            if not text:
                raise MemoryInputError("content must not be empty.")
            if len(text) > CONTENT_MAX:
                raise MemoryInputError(f"content is {len(text)} characters; at most {CONTENT_MAX} are allowed. "
                                       "Keep an entry to one paragraph and put bulk data in a file.")
            out["content"] = text
        if keywords is not None or not partial:
            text = " ".join(str(keywords or "").split())
            if not text:
                raise MemoryInputError("keywords must not be empty: give the synonyms and key terms a search should hit.")
            if len(text) > KEYWORDS_MAX:
                raise MemoryInputError(f"keywords are {len(text)} characters; at most {KEYWORDS_MAX} are allowed.")
            out["keywords"] = text
        if folder_name is not None or not partial:
            out["folder_name"] = folder_of(folder_name)
        return out

    def get(self, entry_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(f"SELECT {ENTRY_COLUMNS} FROM memories WHERE id = ?", (int(entry_id),)).fetchone()
        return dict(row) if row else None

    def create(self, content: Any, keywords: Any, folder_name: Any = None, session_id: str | None = None) -> dict:
        fields = self._clean(content, keywords, folder_name)
        now = time.time()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO memories(content, keywords, folder_name, session_id, created_at, updated_at) "
                "VALUES(?, ?, ?, ?, ?, ?)",
                (fields["content"], fields["keywords"], fields["folder_name"], session_id or None, now, now))
            return self.get(cur.lastrowid)

    def update(self, entry_id: int, content: Any = None, keywords: Any = None, folder_name: Any = None) -> dict:
        """Change the fields given; the session that wrote the entry stays."""
        fields = self._clean(content, keywords, folder_name, partial=True)
        if not fields:
            raise MemoryInputError("Nothing to change: give content, keywords or folder_name.")
        with self._lock:
            if self.get(entry_id) is None:
                raise MemoryInputError(f"No memory entry #{entry_id}.")
            sets = ", ".join(f"{k} = ?" for k in fields)
            self._conn.execute(f"UPDATE memories SET {sets}, updated_at = ? WHERE id = ?",
                               (*fields.values(), time.time(), int(entry_id)))
            return self.get(entry_id)

    def delete(self, ids: list[int]) -> list[int]:
        """Delete these entries; returns the ids that existed."""
        gone: list[int] = []
        with self._lock:
            for i in dict.fromkeys(int(x) for x in ids):
                if self._conn.execute("DELETE FROM memories WHERE id = ?", (i,)).rowcount:
                    gone.append(i)
        return gone

    def search(self, query: str = "", folder_name: str | None = None, session_id: str | None = None,
               limit: int = 20, offset: int = 0, *, include_general: bool = False,
               record_hits: bool = False) -> tuple[int, list[dict]]:
        """(how many entries match, this page of them). With a query, an entry
        matches when any of its words does (see word_condition); the entries
        that hit the most words come first, then by bm25 over the words of
        three characters or more (keywords weigh double; an entry only short
        words hit has no score and comes after), then by project folder boost
        (when `include_general` is set), then by `hit_count`, then newest first.
        `include_general=True` includes general entries (`folder_name IS NULL`)
        alongside exact folder matches so agent searches never miss global rules."""
        where, params = [], []
        folder = folder_of(folder_name)
        folder_boost_sql = ""
        folder_boost_params: list[Any] = []
        if folder:  # the column compares without case, like the file systems that matter
            if include_general:
                where.append("(m.folder_name = ? OR m.folder_name IS NULL)")
                params.append(folder)
                folder_boost_sql = "CASE WHEN m.folder_name = ? THEN 0 ELSE 1 END, "
                folder_boost_params = [folder]
            else:
                where.append("m.folder_name = ?")
                params.append(folder)
        if (session_id or "").strip():
            where.append("m.session_id = ?")
            params.append(session_id.strip())
        limit, offset = max(1, int(limit)), max(0, int(offset))
        words = expand_query_words(query)
        with self._lock:
            if words:
                tests = [word_condition(w) for w in words]
                hits = " + ".join(f"({sql})" for sql, _ in tests)
                hit_params = [v for _, ps in tests for v in ps]
                prefilters = [word_prefilter(w) for w in words]
                if (all(p is not None for p in prefilters)
                        and any(len(w) < TRIGRAM_MIN for w in words)):
                    where.append("(" + " OR ".join(sql for sql, _ in prefilters) + ")")
                    params.extend(v for _, ps in prefilters for v in ps)
                clause = ("WHERE " + " AND ".join(where)) if where else ""
                inner = f"SELECT m.*, {hits} AS hits FROM memories m {clause}"
                total = self._conn.execute(f"SELECT COUNT(*) FROM ({inner}) WHERE hits > 0",
                                           (*hit_params, *params)).fetchone()[0]
                long_words = [w for w in words if len(w) >= TRIGRAM_MIN]
                if long_words:
                    score = ("LEFT JOIN (SELECT rowid, bm25(memories_fts, 1.0, 2.0) AS score FROM memories_fts "
                             "WHERE memories_fts MATCH ?) f ON f.rowid = m.id")
                    score_params = [" OR ".join('"' + w.replace('"', '""') + '"' for w in long_words)]
                    order = f"m.hits DESC, {folder_boost_sql}f.score IS NULL, f.score, m.hit_count DESC, m.updated_at DESC, m.id DESC"
                else:
                    score, score_params = "", []
                    order = f"m.hits DESC, {folder_boost_sql}m.hit_count DESC, m.updated_at DESC, m.id DESC"
                rows = self._conn.execute(
                    f"SELECT {', '.join('m.' + c for c in ENTRY_COLUMNS.split(', '))} FROM ({inner}) m {score} "
                    f"WHERE m.hits > 0 ORDER BY {order} LIMIT ? OFFSET ?",
                    (*hit_params, *params, *score_params, *folder_boost_params, limit, offset)).fetchall()
            else:
                clause = ("WHERE " + " AND ".join(where)) if where else ""
                total = self._conn.execute(f"SELECT COUNT(*) FROM memories m {clause}", params).fetchone()[0]
                order = f"{folder_boost_sql}m.updated_at DESC, m.id DESC"
                rows = self._conn.execute(
                    f"SELECT {ENTRY_COLUMNS} FROM memories m {clause} ORDER BY {order} "
                    f"LIMIT ? OFFSET ?", (*params, *folder_boost_params, limit, offset)).fetchall()
            if record_hits and rows:
                ids = [int(r["id"]) for r in rows]
                marks = ", ".join("?" * len(ids))
                self._conn.execute(
                    f"UPDATE memories SET hit_count = hit_count + 1, last_used_at = ? WHERE id IN ({marks})",
                    (time.time(), *ids),
                )
        return total, [dict(r) for r in rows]

    def folder_names(self) -> list[str]:
        """Every folder name the entries carry, once each (case aside), for the panel's filter."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT folder_name FROM memories WHERE folder_name IS NOT NULL AND folder_name != '' "
                "ORDER BY folder_name").fetchall()
        return [r[0] for r in rows]

    # -- operation guidance (ADR 0110) ----------------------------------------
    GUIDANCE_COLUMNS = "id, text, created_at, updated_at"

    @staticmethod
    def _clean_guidance(text: Any) -> str:
        value = str(text or "").strip()
        if not value:
            raise MemoryInputError("text must not be empty.")
        if len(value) > GUIDANCE_MAX_CHARS:
            raise MemoryInputError(f"text is {len(value)} characters; at most {GUIDANCE_MAX_CHARS} are allowed.")
        return value

    def _bump_guidance_rev(self) -> float:
        """The whole list's last change, strictly increasing so two writes never
        share one value and a session can tell changed from same."""
        row = self._conn.execute("SELECT updated FROM guidance_meta WHERE id = 1").fetchone()
        now = max(time.time(), (row[0] if row else 0.0) + 1e-6)
        self._conn.execute("INSERT INTO guidance_meta(id, updated) VALUES(1, ?) "
                           "ON CONFLICT(id) DO UPDATE SET updated = excluded.updated", (now,))
        return now

    def guidance_rev(self) -> float:
        with self._lock:
            row = self._conn.execute("SELECT updated FROM guidance_meta WHERE id = 1").fetchone()
        return row[0] if row else 0.0

    def guidance_get(self, guidance_id: int) -> dict | None:
        with self._lock:
            row = self._conn.execute(f"SELECT {self.GUIDANCE_COLUMNS} FROM guidance WHERE id = ?",
                                     (int(guidance_id),)).fetchone()
        return dict(row) if row else None

    def guidance_list(self) -> list[dict]:
        """Every entry newest (largest id) first, the order the panel shows —
        the same order the prompt's standing_guidance section renders."""
        with self._lock:
            rows = self._conn.execute(f"SELECT {self.GUIDANCE_COLUMNS} FROM guidance ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    def guidance_entries(self) -> list[dict]:
        """The id and text of every entry, newest (largest id) first — the
        shape the prompt's standing_guidance section renders, one `#id text`
        line each."""
        with self._lock:
            rows = self._conn.execute("SELECT id, text FROM guidance ORDER BY id DESC").fetchall()
        return [{"id": r[0], "text": r[1]} for r in rows]

    def guidance_add(self, text: Any) -> dict:
        """Add one entry; a list already at GUIDANCE_MAX_ENTRIES first moves its
        smallest id (its oldest entry) into the memory entries — archived under
        GUIDANCE_ARCHIVE_MARKER with fixed keywords, so nothing is lost and
        memory_search finds it (ADR 0110). The list stays a rolling record of
        the latest guidance and no add ever fails for being full."""
        value = self._clean_guidance(text)
        now = time.time()
        with self._lock:
            evicted = None
            archived = None
            if self._conn.execute("SELECT COUNT(*) FROM guidance").fetchone()[0] >= GUIDANCE_MAX_ENTRIES:
                evicted = self._conn.execute("SELECT MIN(id) FROM guidance").fetchone()[0]
                old = self._conn.execute("SELECT text FROM guidance WHERE id = ?", (evicted,)).fetchone()["text"]
                self._conn.execute("DELETE FROM guidance WHERE id = ?", (evicted,))
                fields = self._clean(f"{GUIDANCE_ARCHIVE_MARKER}{old}", GUIDANCE_ARCHIVE_KEYWORDS, None)
                cur = self._conn.execute(
                    "INSERT INTO memories(content, keywords, folder_name, session_id, created_at, updated_at) "
                    "VALUES(?, ?, ?, ?, ?, ?)",
                    (fields["content"], fields["keywords"], None, None, now, now))
                archived = cur.lastrowid
            rev = self._bump_guidance_rev()
            cur = self._conn.execute("INSERT INTO guidance(text, created_at, updated_at) VALUES(?, ?, ?)",
                                     (value, now, now))
            row = self._conn.execute(f"SELECT {self.GUIDANCE_COLUMNS} FROM guidance WHERE id = ?",
                                     (cur.lastrowid,)).fetchone()
        return {**dict(row), "evicted": evicted, "archived": archived, "list_updated": rev}

    def guidance_update(self, guidance_id: int, text: Any) -> dict:
        """The panel's edit; the model has neither update nor delete, a change
        is a new entry and the old one ages out."""
        value = self._clean_guidance(text)
        with self._lock:
            if self.guidance_get(guidance_id) is None:
                raise MemoryInputError(f"No guidance entry #{guidance_id}.")
            rev = self._bump_guidance_rev()
            self._conn.execute("UPDATE guidance SET text = ?, updated_at = ? WHERE id = ?",
                               (value, time.time(), int(guidance_id)))
        return {**self.guidance_get(guidance_id), "list_updated": rev}

    def guidance_delete(self, ids: list[int]) -> list[int]:
        """Delete these entries; returns the ids that existed. The panel's
        tool: the model has no delete, overflow ages entries out instead."""
        gone: list[int] = []
        with self._lock:
            wanted = list(dict.fromkeys(int(x) for x in ids))
            found = [i for i in wanted if self._conn.execute("SELECT 1 FROM guidance WHERE id = ?", (i,)).fetchone()]
            if found:
                self._bump_guidance_rev()
                marks = ", ".join("?" * len(found))
                self._conn.execute(f"DELETE FROM guidance WHERE id IN ({marks})", found)
                gone = found
        return gone


# -- the tools ---------------------------------------------------------------------
TOOL_NAMES = ("memory_search", "write_memory", "memory_delete", "write_guidance")


def _when(ts: float | None) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(ts)) if ts else "-"


def format_entry(e: dict) -> str:
    head = [f"#{e['id']}", f"folder: {e['folder_name'] or '(general)'}"]
    if e.get("session_id"):
        head.append(f"session: {e['session_id']}")
    head.append(f"updated: {_when(e['updated_at'])}")
    return " · ".join(head) + f"\nkeywords: {e['keywords']}\n{e['content']}"


def memory_tools(memory: Memory) -> list[Tool]:
    """The memory tools (ADR 0054). Entries are written with the session of the
    turn that writes them."""

    def _session(ctx) -> str | None:
        return (getattr(ctx, "task", None) or {}).get("session_id") or None

    def _int(value: Any, name: str) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            raise ToolError(f"{name} must be an integer.")

    async def _search(args: dict, ctx) -> str:
        limit = min(max(1, _int(args.get("limit", 20) or 20, "limit")), SEARCH_LIMIT_MAX)
        offset = max(0, _int(args.get("offset", 0) or 0, "offset"))
        query = str(args.get("query") or "")
        folder = args.get("folder_name")
        include_general = bool(folder) and args.get("strict_folder") is not True
        try:
            total, items = memory.search(query, folder, args.get("session_id"), limit, offset,
                                         include_general=include_general, record_hits=True)
        except MemoryInputError as e:
            raise ToolError(str(e))
        if not items:
            return ("No memory entries match." if total == 0
                    else f"{total} entries match; none at offset {offset}.")
        head = f"{total} entr{'y' if total == 1 else 'ies'} match"
        if total > offset + len(items) or offset:
            head += f"; showing {offset + 1}–{offset + len(items)}"
        return head + "\n\n" + "\n\n".join(format_entry(e) for e in items)

    async def _write_memory(args: dict, ctx) -> str:
        if args.get("id") is None:
            try:
                e = memory.create(args.get("content"), args.get("keywords"), args.get("folder_name"), _session(ctx))
            except MemoryInputError as err:
                raise ToolError(str(err))
            return f"Created memory entry #{e['id']}."
        try:
            e = memory.update(_int(args["id"], "id"), args.get("content"), args.get("keywords"),
                              args.get("folder_name"))
        except MemoryInputError as err:
            raise ToolError(str(err))
        return f"Updated memory entry #{e['id']}."

    async def _delete(args: dict, ctx) -> str:
        ids = args.get("ids")
        if not isinstance(ids, list) or not ids:
            raise ToolError("ids must be a non-empty array of entry ids (from memory_search).")
        wanted = [_int(i, "each id") for i in ids]
        gone = memory.delete(wanted)
        missing = [i for i in dict.fromkeys(wanted) if i not in gone]
        text = f"Deleted {len(gone)} memory entr{'y' if len(gone) == 1 else 'ies'}"
        text += (": " + ", ".join(f"#{i}" for i in gone)) if gone else ""
        if missing:
            text += "; not found: " + ", ".join(f"#{i}" for i in missing)
        return text + "."

    async def _write_guidance(args: dict, ctx) -> str:
        try:
            row = memory.guidance_add(args.get("text"))
        except MemoryInputError as err:
            raise ToolError(str(err))
        text = f"Saved guidance entry #{row['id']}."
        if row.get("evicted") is not None:
            text += (f" The list was full, so guidance entry #{row['evicted']} — the oldest — moved into "
                     f"the memory entries as memory entry #{row['archived']} (marker 【操作指引存档】, keywords "
                     f"\"{GUIDANCE_ARCHIVE_KEYWORDS}\"), keeping the list at {GUIDANCE_MAX_ENTRIES}; "
                     "memory_search finds it.")
        text += (" It enters the standing_guidance section every new session starts with; sessions already "
                 "running pick it up on their first turn of a later day, when their prompt cache has "
                 "lapsed anyway.")
        return text

    folder_desc = ("For an entry about the work in one folder: the name of the working directory's folder (the "
                   "last component of its path, not the path). Leave it out for a general entry.")
    return [
        Tool(
            "memory_search",
            "Search the memory entries every session of this service shares: facts, preferences, conventions "
            "and lessons kept from earlier work. Any word in query may match; entries that hit the most words "
            f"come first, then the best matches. A word of {TRIGRAM_MIN} characters or more matches as a "
            f"substring of the content or keywords; a shorter word matches the keywords only, as a whole word "
            "when it is letters and digits (AI, UI), else as a substring. Without a query, lists the entries "
            "the filters leave, newest first.",
            {"type": "object", "properties": {
                "query": {"type": "string", "description": "Words to look for, separated by spaces."},
                "folder_name": {"type": "string", "description": "Prefer entries filed under this folder name (also includes general entries unless strict_folder is true)."},
                "strict_folder": {"type": "boolean", "description": "When true with folder_name, exclude general entries."},
                "session_id": {"type": "string", "description": "Only entries written in this session."},
                "limit": {"type": "integer", "description": f"Entries to return, default 20, at most {SEARCH_LIMIT_MAX}."},
                "offset": {"type": "integer", "description": "Entries to skip, for the next page."},
            }},
            _search,
        ),
        Tool(
            "write_memory",
            "Create or update a memory entry — a fact, preference, convention or lesson that every later "
            "session can find. Without an id it creates the entry: content and keywords are required. With an "
            "id (from memory_search) it changes only the fields you pass, and folder_name set to an empty "
            "string makes the entry general. Search first and update a similar entry instead of adding "
            "another. For facts, background and lessons; when the request is an operation rule for your own "
            "later work (a way of working, a step, a constraint, a preference on how the work is done), use "
            "write_guidance instead.",
            {"type": "object", "properties": {
                "id": {"type": "integer", "description": "The entry to change (from memory_search); leave it out to create a new entry."},
                "content": {"type": "string", "description": f"The fact, one self-contained paragraph, at most {CONTENT_MAX} characters. Required when creating."},
                "keywords": {"type": "string", "description": f"Synonyms, other-language names and key terms a search should hit, separated by spaces, at most {KEYWORDS_MAX} characters. Put short terms (abbreviations, two-character words) here: a search word shorter than {TRIGRAM_MIN} characters matches the keywords only. Required when creating."},
                "folder_name": {"type": "string", "description": folder_desc},
            }},
            _write_memory,
        ),
        Tool(
            "memory_delete",
            "Delete memory entries that are wrong or no longer true (ids from memory_search).",
            {"type": "object", "properties": {
                "ids": {"type": "array", "items": {"type": "integer"}, "description": "The entries to delete."},
            }, "required": ["ids"]},
            _delete,
        ),
        Tool(
            "write_guidance",
            "Add one standing guidance entry: a short, durable instruction that every session of this "
            "service — conversation or AgentTask — sees at startup, in the standing_guidance section "
            f"before the memory. At most {GUIDANCE_MAX_CHARS} characters per entry. The list keeps the "
            f"latest {GUIDANCE_MAX_ENTRIES} entries: an add to a full list automatically moves the "
            "entry with the smallest id (the oldest) into the memory entries, where memory_search "
            "still finds it — so there is no delete; to change or retire a line, add the new wording "
            "and let the old one age out. The entries are shared by every session; keep them few, "
            "general and worth following every time. Pick this over write_memory when the user's "
            "request to remember or note something is an operation rule for your own later work; "
            "facts, background and lessons go to write_memory.",
            {"type": "object", "properties": {
                "text": {"type": "string", "description": f"The instruction, at most {GUIDANCE_MAX_CHARS} characters."},
            }, "required": ["text"]},
            _write_guidance,
        ),
    ]
