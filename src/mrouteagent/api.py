"""HTTP API behind the panel."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import math
import os
import platform
import time
from typing import Any
from pathlib import Path
from urllib.parse import quote, urlparse, urlsplit, urlunsplit

import httpx
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from . import SERVER_NAME, __version__, asr, attachments, assistant, integrations, llm, ocr, skills
from . import modelimport
from . import project_mcp
from . import schedules as sched
from . import activity
from . import prices
from . import terminal
from .assistant import ASSISTANT_CALLER
from .db import LastAdminError
from .tools import bgshell
from .agent import compaction_threshold, model_label, session_options, system_instructions_file
from .auth import WRITE_METHODS, extract_token
from .defaults import (ARCHIVE_RETENTION_MAX, ARCHIVE_RETENTION_MIN, RETENTION_MAX, RETENTION_MIN,
                       COMPACTION_THRESHOLD_MAX,
                       COMPACTION_THRESHOLD_MIN, DEFAULT_MODE_PROMPTS, DEFAULT_SETTINGS,
                       DEFAULT_SYSTEM_PROMPT, DEFAULT_TOOL_DESCRIPTIONS)
from .downstream import parse_mcp_servers
from .memory import GUIDANCE_MAX_CHARS, GUIDANCE_MAX_ENTRIES, MemoryInputError
from .tasktools import DESCRIPTIONS_KEY, INPUT_SCHEMAS, model_tool_name, tool_descriptions
from .scheduler import Scheduler
from .tasks import TurnNotInterruptible, prerequisite_results
from .tools.shell import local_cwd
from .tools import builtin_tools

# A masked secret is shown with this in place of the hidden part; a value that
# holds it comes back from the panel as "unchanged". OLD_MASK is the marker of
# earlier versions, still recognised from a page loaded before an upgrade.
MASK = "•"
OLD_MASK = "…"
SECRET_SETTINGS = ("tavily_api_key", "firecrawl_api_key")
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def allowed_origin(origin: str, host: str) -> bool:
    """Whether a browser page from `origin` may use the API.

    A page on this machine always may. Beyond it only the panel itself: a page
    whose origin is the very address the request went to (`host`, the Host
    header), and only when that address is a literal IP. Any web page can point
    a DNS name of its own at this service and then look same-origin; it cannot
    do that with an IP (ADR 0044)."""
    parsed = urlparse(origin)
    name = parsed.hostname or ""
    if name in LOCAL_HOSTS:
        return True
    if not parsed.netloc or parsed.netloc.lower() != (host or "").lower():
        return False
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def mask(secret: str) -> str:
    """A secret at about its real length: the first few and last 4 characters
    with a bullet for each hidden one (24 at most), so a saved key looks like a
    key. Shorter than 16 characters, none of it is shown."""
    if not secret:
        return ""
    n = len(secret)
    if n < 16:
        return MASK * max(n, 8)
    head = min(8, n // 4)
    return secret[:head] + MASK * min(n - head - 4, 24) + secret[-4:]


def keep_or_replace(new: str | None, old: str) -> str:
    """A masked or missing secret from the panel means 'unchanged'."""
    if new is None or MASK in new or OLD_MASK in new:
        return old
    return new.strip()


GEN_KINDS = ("image", "video")
GEN_PROTOCOLS = ("openai", "comfyui", "comfy_router")
GEN_PROBE_TIMEOUT_S = 8.0  # 连通性探测固定 8 秒，与生成请求自己的超时分开


class GenerationServiceIn(BaseModel):
    """一张生成服务卡片（ADR 0091）。字段留空表示沿用已保存的值；
    `api_key` 为空串或打码串永远表示「不改」，所以 GET 不返回原文。"""
    protocol: str | None = None
    base_url: str | None = None
    api_key: str = ""
    timeout_s: Any = None
    model: str | None = None
    size: str | None = None
    batch_size: Any = None
    workflow_template: str | None = None
    body_template: str | None = None


class ProviderIn(BaseModel):
    name: str
    base_url: str
    api_key: str | None = None
    api_key_env: str = ""
    api_protocol: str = "chat_completions"  # wire protocol: chat_completions | responses | anthropic
    enabled: bool = True


class ModelIn(BaseModel):
    provider_id: int
    model: str
    label: str = ""
    tier: int = 1
    context_window: int
    max_output_tokens: int | None = None
    concurrency: int = 0  # calls in flight at once; 0 means no limit
    effort_param: str = ""  # thinking-strength request field; empty means not sent
    effort_value: str = ""
    vision: bool = False  # takes images, ticked by hand (ADR 0053)
    api_protocol: str = ""  # optional override: '' (inherit provider) | chat_completions | responses | anthropic
    cache_strategy: str = "auto"  # prompt cache protocol: auto | openai_key | anthropic | off
    first_token_timeout_s: float | None = None  # optional per-model first-token timeout override
    idle_timeout_s: float | None = None  # optional per-model mid-stream idle timeout override
    enabled: bool = True
    # yuan per million tokens for the estimated bill (ADR 0105); input and
    # output both empty: not billed; cache empty: cached input at the input price
    price_input: float | None = None
    price_output: float | None = None
    price_cache: float | None = None


# The thinking-strength fields the panel may pick and the levels each accepts.
# Values are strings here; effort_body() types them on the way out.
EFFORT_PARAMS = {
    "reasoning_effort": ("minimal", "low", "medium", "high"),  # OpenAI style
    "reasoning": ("low", "medium", "high"),
    "enable_thinking": ("true", "false"),
    "reasoning_budget": ("0", "1024", "8192", "16384", "32768"),
}


class ModelImportIn(BaseModel):
    """模型导入请求：从之前的一次扫描里导入一个 agent 勾选的模型（ADR 0072）。"""
    scan_id: str  # POST /import/models/scan 返回的扫描 id
    agent: str  # 扫描结果里 agent 的 key，"<id>@<主目录>"
    picks: list[str]  # 要导入的模型条目，扫描结果里的 pick
    include_failed: bool = False  # 是否也导入探测失败的模型


# 扫描结果可用于导入的时长（秒）：够人勾选，又不至于让写入的内容和看到的对不上（ADR 0072）。
IMPORT_SCAN_TTL_S = 600


# How long the stats page's refresh waits for Magpie's log before going on (ADR 0105).
PROVIDER_COSTS_WAIT_S = 10.0


class SettingsIn(BaseModel):
    mcp_enabled: bool | None = None
    currency: str | None = None  # "CNY" or "USD" (ADR 0105)
    max_concurrency: int | None = None
    task_timeout_s: float | None = None
    chat_timeout_s: float | None = None
    idle_timeout_s: float | None = None
    command_timeout_s: float | None = None
    command_timeout_max_s: float | None = None
    first_token_timeout_s: float | None = None
    max_steps_task: int | None = None
    max_steps_chat: int | None = None
    default_session_project_instructions: bool | None = None  # the project-instructions default of a new chat session (ADR 0030)
    default_session_system_instructions: bool | None = None  # the same, for the system's own AGENTS.md (ADR 0030)
    model_sort_chat: str | None = None  # auto selection order for chat turns: low | high | usage | delivery | speed
    model_sort_task: str | None = None  # the same, for MCP tasks; also "random" (ADR 0033)
    # the model choice a new chat dialog opens with: "last" (ADR 0027), "random" (ADR 0033) or an auto order
    default_chat_choice: str | None = None
    default_session_mcp: bool | None = None  # the project-MCP default of a new chat session
    default_session_system_mcp: bool | None = None  # the system-MCP default; unset follows the one above
    default_session_skills: bool | None = None
    default_session_system: bool | None = None
    default_session_schedules: bool | None = None
    default_session_tasks: bool | None = None  # the task-tools default of a new chat session
    default_session_bash_bg: bool | None = None  # the background-shell switch a new chat session starts with
    default_session_modify_exec: bool | None = None  # the common modify-and-execute switch a new chat session starts with
    task_bash_background: bool | None = None  # whether a task's model gets the background shell tools (ADR 0026)
    task_modify_exec: bool | None = None  # whether a task's model gets the common modify-and-execute tools (write, edit, bash, powershell, execute_sql)
    task_system_mcp: bool | None = None  # whether a task's model gets the system MCP servers' tools (ADR 0035)
    task_system_skills: bool | None = None  # the same, for the system skills
    task_system_instructions: bool | None = None  # the same, for the system's own AGENTS.md
    default_session_vision: bool | None = None  # the image switch a new chat session starts with (ADR 0053)
    default_session_image_gen: bool | None = None  # image-generation switch for new chat sessions (ADR 0091)
    default_session_video_gen: bool | None = None  # video-generation switch for new chat sessions (ADR 0091)
    task_vision: bool | None = None  # whether an AgentTask keeps tool images and gets view_image (ADR 0053)
    task_generate_image: bool | None = None  # whether AgentTasks get image-generation tools (ADR 0091)
    task_generate_video: bool | None = None  # whether AgentTasks get video-generation tools (ADR 0091)
    default_session_memory: bool | None = None  # the memory switch a new chat session starts with (ADR 0054)
    task_memory: bool | None = None  # whether an AgentTask gets the memory tools (ADR 0054)
    cooldown_s: float | None = None
    pinned_model_retries: int | None = None  # extra calls on a pinned model after a failed call
    auto_model_retries: int | None = None  # extra same-model calls before an automatic model cools down
    auto_failover_models: int | None = None  # max distinct models tried in one automatic turn
    # The chat default of the compaction threshold, a fraction of the context window (ADR 0059).
    compaction_threshold_chat: float | None = None
    soft_trim_threshold: float | None = None  # 0 disables observation masking; else 0.2–0.9
    compaction_cache_reuse: bool | None = None
    summary_model_id: int | None = None  # 0 = follow current/task model
    mcp_defer_threshold: int | None = None  # 0 disables deferred MCP tool schema loading
    retention_days: float | None = None
    # How long a hard-deleted session's archive is kept (ADR 0067).
    archive_retention_days: float | None = None
    probe_programs: str | None = None
    tavily_api_key: str | None = None
    firecrawl_api_key: str | None = None
    system_prompt: str | None = None
    mode_prompts: dict[str, str] | None = None
    tool_descriptions: dict[str, str] | None = None
    # The integration settings (ADR 0057, 0058): the switch, and what every
    # integration session runs under; the working root is fixed.
    integration_enabled: bool | None = None
    integration_model_id: int | None = None  # 0 = automatic
    integration_model_sort: str | None = None
    integration_max_steps: int | None = None  # 0 = no cap
    integration_timeout_s: int | None = None  # 0 = no limit
    integration_compaction_threshold: float | None = None  # a fraction of the context window (ADR 0059)
    integration_switches: dict[str, bool] | None = None


class DownstreamImport(BaseModel):
    json_text: str


class DownstreamIn(BaseModel):
    """One system MCP server as the edit dialog sends it: its name and its
    config object (the value under its name in an mcpServers JSON)."""
    name: str
    config: dict


class SessionUpdateIn(BaseModel):
    title: str | None = None
    # The session's model choice, two exclusive shapes: a positive `model_id`
    # pins the session to that model (no automatic switching), `auto_order` —
    # one of the scheduler's sort orders, or "auto" meaning the system setting
    # `model_sort_chat` — selects automatically. Setting one clears the other;
    # the legacy 0/-1 sentinels are gone: 0 and negatives are rejected.
    model_id: int | None = None
    auto_order: str | None = None
    # Draw one model at random, now, and pin the session to it (ADR 0033): a
    # one-shot action, not a stored state. Exclusive with the two above.
    random_model: bool | None = None
    project_mcp: bool | None = None  # whether this session's turns get the repository's .mcp.json tools
    system_mcp: bool | None = None  # whether they get the panel's servers and the task tools
    mcp: bool | None = None  # legacy single switch: maps to system_mcp
    skills: bool | None = None  # whether they get the skills of the working directory at all
    system: bool | None = None  # whether they also get the system's skills
    skills_off: list[str] | None = None  # names of the skills switched off one by one
    schedules: bool | None = None  # whether this session's model gets the schedule_* tools
    tasks: bool | None = None  # whether its top-level turns get this service's four task tools
    bash_bg: bool | None = None  # whether it gets the background shell tools (ADR 0026)
    modify_exec: bool | None = None  # whether it gets the common modify-and-execute tools (write, edit, bash, powershell, execute_sql)
    vision: bool | None = None  # the image switch: images can be sent, tool images are kept, view_image (ADR 0053)
    image_gen: bool | None = None  # the image-generation switch (ADR 0091)
    video_gen: bool | None = None  # the video-generation switch (ADR 0091)
    memory: bool | None = None  # the memory switch: memory tools plus their prompt section (ADR 0054)
    max_steps: int | None = None  # the tool-call (step) limit per turn; omitted keeps the current one, null follows the system default, 0 = no limit
    # The time limit per turn in seconds, the same way: omitted keeps it, null follows
    # the chat setting chat_timeout_s, 0 = no limit. No dialog shows it yet (ADR 0047).
    timeout_s: float | None = None
    # The compaction threshold, a fraction of the context window in [0.2, 0.95],
    # the same way: omitted keeps it, null follows the chat setting
    # compaction_threshold_chat (ADR 0059).
    compaction_threshold: float | None = None
    marker: str | None = None  # an emoji shown in front of the turn count in the list; '' clears it
    # The mark status (ADR 0056): in_progress, follow_up, done, cancelled, or '' to clear the status shown
    # until the next turn moves (stored as "cleared"). Not part of a new session.
    flag: str | None = None


class SessionIn(SessionUpdateIn):
    """A new conversation: the working directory it lives in plus, as the panel's
    new-session dialog sends them, the settings it starts with. Every settings
    field means what it means on `PUT /sessions/{id}`, and a field left out keeps
    the value the service would have chosen on its own."""
    cwd: str
    # "last" pins the session to the last-used model (ADR 0027), a snapshot of
    # settings.last_chat_model_id taken when the conversation is created.
    last_model: bool | None = None


# The settings fields of both bodies, everything but the working directory: what
# a new session may be given, and what an existing one may be changed to.
_SESSION_SETTINGS_FIELDS = ("title", "model_id", "last_model", "random_model", "auto_order", "project_mcp", "system_mcp", "mcp", "skills",
                            "system", "skills_off", "schedules", "tasks", "bash_bg", "modify_exec", "vision", "image_gen", "video_gen", "memory", "max_steps",
                            "timeout_s", "compaction_threshold", "marker")


# The marks a user can set on a session (ADR 0056). "cancelled" is shown like a
# cancelled turn; it and "done" give way to the next turn. "in_progress" and
# "follow_up" stay; while a turn runs, "in_progress" shows it running.
MARKS = ("in_progress", "follow_up", "done", "cancelled")


def _check_threshold(name: str, value: Any) -> None:
    """A compaction threshold as the API takes it: a fraction of the context
    window in [0.2, 0.95] (ADR 0049, 0059)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not COMPACTION_THRESHOLD_MIN <= value <= COMPACTION_THRESHOLD_MAX:
        raise HTTPException(400, f"{name} must be between {COMPACTION_THRESHOLD_MIN} and {COMPACTION_THRESHOLD_MAX}")


def _show_flag(row: dict) -> None:
    """One row of the session list as it is shown (ADR 0056): one status, the
    mark the user set or else the last turn's. `turn_status` keeps the turn's
    own, which the panel watches to notice a turn finishing; `flag` is the mark
    in force, '' when none."""
    flag = row.get("flag") or ""
    row["turn_status"] = row.get("status")
    if flag == "in_progress" and row["turn_status"] == "running":
        row["status"] = "running"  # the running dots, as for any turn at work
    elif flag in MARKS:
        row["status"] = flag
    elif flag == "cleared":
        row["status"] = None
    row["flag"] = flag if flag in MARKS else ""


class TaskIn(BaseModel):
    instruction: str
    cwd: str
    timeout_s: float | None = None


class MessageIn(BaseModel):
    text: str
    caller: str = "panel"
    interrupt: bool = False  # cut in: stop the turn in progress and start at once (ADR 0036)
    attachments: list[str] = []  # ids of uploaded images the message carries (ADR 0053)


class CompactIn(BaseModel):
    instructions: str = ""
    caller: str = "panel"
    caller: str = "panel"


class ScheduleIn(BaseModel):
    prompt: str
    kind: str = "cron"
    cron: str = ""
    at: str | float | None = None
    interval_s: int | None = None
    enabled: bool = True


class ScheduleUpdateIn(BaseModel):
    enabled: bool | None = None
    prompt: str | None = None


class EnabledIn(BaseModel):
    enabled: bool


class SystemInstructionsIn(BaseModel):
    content: str


class SystemSkillImportIn(BaseModel):
    source: str  # git | zip | dir
    value: str


class TokenIn(BaseModel):
    name: str = ""
    external: bool = False  # may call the integration API (ADR 0057)
    admin: bool = False  # may manage the tokens (ADR 0061)
    terminal: bool | None = None  # may use the web terminal (ADR 0062); left out it follows admin
    webhook: bool = False  # may wake the sentinel (ADR 0073)


class TokenUpdateIn(BaseModel):
    """The permissions to change; one left out keeps its value (ADR 0061)."""
    external: bool | None = None
    admin: bool | None = None
    terminal: bool | None = None
    webhook: bool | None = None


class MemoryEntryIn(BaseModel):
    """A memory entry as the panel writes it (ADR 0054). On PUT a field left
    out keeps its value; folder_name "" makes the entry general."""
    content: str | None = None
    keywords: str | None = None
    folder_name: str | None = None


class MemoryDeleteIn(BaseModel):
    ids: list[int]


class GuidanceIn(BaseModel):
    """One operation guidance entry as the panel writes it (ADR 0110)."""
    text: str


def build_api(state: Any) -> FastAPI:
    api = FastAPI(title=SERVER_NAME, version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    db = state.db

    @api.middleware("http")
    async def local_origin_only(request: Request, call_next):
        # The panel can configure tools that run commands, so a web page opened
        # in the same browser must not be able to drive this API.
        origin = request.headers.get("origin")
        if origin and not allowed_origin(origin, request.headers.get("host", "")):
            return JSONResponse({"detail": "cross-origin requests are not allowed"}, status_code=403)
        # Writes need an access token; reads stay open so the panel can browse.
        # The MCP endpoint is checked separately, in McpSwitch.
        if request.method in WRITE_METHODS:
            row = db.find_token(extract_token(request.headers))
            if row is None:
                return JSONResponse({"detail": "missing or invalid access token"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
            db.touch_token(row["id"])
        return await call_next(request)

    # -- meta ----------------------------------------------------------------
    @api.get("/meta")
    def meta():
        settings = {k: db.get_setting(k) for k in DEFAULT_SETTINGS}
        return {
            "name": SERVER_NAME, "version": __version__, "mcp_enabled": bool(settings["mcp_enabled"]),
            "os": f"{platform.system()} {platform.release()}",
            "builtin_tools": [{"name": t.name, "description": t.description} for t in builtin_tools(settings)],
            # the task tools: their name on the MCP endpoint, and the name the model of a chat
            # message or panel task calls them by
            "task_tools": [{"name": name, "model_name": model_tool_name(name)} for name in INPUT_SCHEMAS],
            # Text recognition for models that cannot see images, an optional install (ADR 0053).
            "ocr": {"available": ocr.available(), "install": ocr.INSTALL_HINT},
            # 语音输入的本机识别：运行时与模型的状态，面板据此显示下载进度或失败原因（ADR 0060）。
            "asr": state.asr.status(),
            # Whether the top bar shows the integration page (ADR 0057); read once per page load.
            "integrations_enabled": bool(settings["integration_enabled"]),
            # Whether the top bar shows the assistant tab (ADR 0073).
            "assistant_enabled": bool(settings["assistant_enabled"]),
        }

    # -- sessions ------------------------------------------------------------
    # Handlers that start or cancel work are `async def`: they must run on the
    # event loop, where the task manager lives, not in FastAPI's thread pool.
    @api.get("/sessions")
    def list_sessions(source: str = "", q: str = "", limit: int = 50, offset: int = 0):
        # Deleted sessions live in the recycle bin (GET /trash), not in any list here;
        # integration sessions only on the integration page (ADR 0057), the
        # assistant's session only on the assistant tab (ADR 0073).
        where, params = ["s.deleted_at IS NULL", "s.ext_source = ''", "s.caller != 'assistant'"], []
        if source:
            where.append("s.source = ?")
            params.append(source)
        for word in q.split():  # every word must appear somewhere in the session
            where.append("(s.title LIKE ? OR s.cwd LIKE ? OR s.id IN (SELECT session_id FROM tasks "
                         "WHERE instruction LIKE ? OR id LIKE ? OR IFNULL(result, '') LIKE ?))")
            params += [f"%{word}%"] * 5
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        total = db.one(f"SELECT COUNT(*) AS n FROM sessions s {clause}", params)["n"]
        rows = db.all(
            f"SELECT s.id, s.title, s.cwd, s.source, s.caller, s.marker, s.flag, s.created_at, s.updated_at, "
            f"s.options, s.ext_source, "
            f"(SELECT COUNT(*) FROM tasks t WHERE t.session_id = s.id) AS turns, "
            f"COALESCE((SELECT status FROM tasks t WHERE t.session_id = s.id AND t.status IN ('queued', 'running') "
            f"ORDER BY t.rowid LIMIT 1), "  # the turn in progress, not a message waiting behind it
            f"(SELECT status FROM tasks t WHERE t.session_id = s.id ORDER BY created_at DESC LIMIT 1)) AS status, "
            f"(SELECT t.context_tokens FROM tasks t WHERE t.session_id = s.id AND t.context_tokens > 0 AND t.context_window > 0 "
            f"ORDER BY t.created_at DESC LIMIT 1) AS context_tokens, "
            f"(SELECT t.context_window FROM tasks t WHERE t.session_id = s.id AND t.context_tokens > 0 AND t.context_window > 0 "
            f"ORDER BY t.created_at DESC LIMIT 1) AS context_window "
            f"FROM sessions s {clause} ORDER BY s.updated_at DESC LIMIT ? OFFSET ?",
            [*params, max(1, min(limit, 200)), max(0, offset)],
        )
        defaults = {key: db.get_setting(key) for key in ("compaction_threshold_chat", "integration_compaction_threshold")}
        for row in rows:
            _show_flag(row)
            # Where this conversation's next turn compacts, for the list's 🧮 marking (ADR 0059).
            row["compaction_threshold"] = compaction_threshold(
                row, "chat" if row["source"] == "chat" else "task", defaults)
            del row["options"], row["ext_source"]
        return {"total": total, "items": rows, "running": len(state.tasks.running), "queued": len(state.tasks.queue)}

    @api.get("/trash")
    def list_trash(limit: int = 10, offset: int = 0):
        """Sessions the user deleted, newest deletion first. The panel shows
        them 20 to a page and the page size is fixed, so the cap is 20."""
        return {
            "total": db.count_trash(),
            "items": db.list_trash(max(1, min(limit, 20)), max(0, offset)),
        }

    def _draw_model() -> dict:
        """The model a "random" choice lands on (ADR 0033): uniform over the
        enabled models that are not cooling down. None to draw from is the
        caller's answer, not a silent fallback to some other choice."""
        model = state.scheduler.draw()
        if model is None:
            raise HTTPException(400, "no model to draw from: none configured, or all are disabled or cooling down")
        return model

    def _attachments_out(raw: str | None) -> list[dict]:
        """The images of a message as the panel and the TUI draw them; one
        whose file is gone is still listed, marked missing (ADR 0053)."""
        out = []
        for image_id in json.loads(raw or "[]"):
            if attachments.LEGACY_AUDIO_ID_RE.match(image_id):
                continue  # 改写前的语音输入留下的录音，不再显示（ADR 0060）
            row = state.agent.store.get(image_id)
            out.append({"id": image_id, "mime": row["mime"] if row else "",
                        "width": row["width"] if row else 0, "height": row["height"] if row else 0,
                        "missing": row is None})
        return out

    def _session(session_id: str) -> dict:
        session = db.get_session(session_id)
        if not session or session["deleted_at"]:
            raise HTTPException(404, "session not found")
        del session["messages"]  # the model-side history; the panel shows the trace instead
        session["flag"] = session["flag"] if session["flag"] in MARKS else ""
        session["options"] = session_options(session)
        tasks = db.all("SELECT * FROM tasks WHERE session_id = ? ORDER BY created_at", (session_id,))
        for t in tasks:
            t["models"] = json.loads(t["models"])
            t["attachments"] = _attachments_out(t.get("attachments"))
            if t["status"] == "queued" and t["id"] in state.tasks.queue:
                t["queue_position"] = list(state.tasks.queue).index(t["id"]) + 1
        session["tasks"] = tasks
        return session

    @api.post("/sessions")
    async def create_session(body: SessionIn):
        cwd = os.path.abspath(os.path.expanduser(local_cwd(body.cwd.strip())))
        if not os.path.isdir(cwd):
            raise HTTPException(400, f"not a directory: {cwd}")
        if body.random_model:
            # "Random" in the new-session dialog (ADR 0033): one model drawn now
            # and pinned like any other. Drawn before the session exists, so
            # nothing to draw from creates nothing.
            if body.last_model or body.model_id is not None or body.auto_order is not None:
                raise HTTPException(400, "random_model excludes model_id, auto_order and last_model")
            body = body.model_copy(update={"model_id": _draw_model()["id"], "random_model": None})
        if body.last_model:
            # Pin the new conversation to the last-used model, a one-shot snapshot
            # (ADR 0027). The dialog offers the choice even with no record, or one
            # pointing at a deleted model: creating then fails, and like the
            # random draw it is checked before the session exists, so a refusal
            # leaves nothing behind.
            last_id = int(state.db.get_setting("last_chat_model_id") or 0)
            last_model = db.get_model(last_id) if last_id >= 1 else None
            if last_model is None or not last_model["provider_enabled"]:
                raise HTTPException(400, "no last-used model")
            body = body.model_copy(update={"model_id": last_id, "last_model": None})
        session_id = state.tasks.create_session(cwd, title=(body.title or "").strip())
        body = body.model_copy(update={"flag": None})  # a new session starts unmarked (ADR 0056)
        # The settings the dialog chose go through the same handler the dialog
        # uses afterwards, so the two can never disagree about a field. Nothing
        # chosen means nothing to apply: the session keeps the system defaults
        # it was created with (ADR 0025).
        if any(getattr(body, name) is not None for name in _SESSION_SETTINGS_FIELDS):
            rename_session(session_id, body)
        return _session(session_id)

    # Registered before /sessions/{session_id}: the word "defaults" must not be
    # read as a session id.
    @api.get("/sessions/defaults")
    def session_defaults(cwd: str = ""):
        """The switches a new conversation would start with — the system
        defaults of the chat settings page, the same everywhere (ADR 0025),
        shown in the panel's new-session dialog. `cwd` is accepted but no
        longer changes the answer."""
        if cwd.strip():
            cwd = os.path.abspath(os.path.expanduser(local_cwd(cwd.strip())))
            if not os.path.isdir(cwd):
                raise HTTPException(400, f"not a directory: {cwd}")
        else:
            cwd = ""
        opts = skills.options(state.tasks.new_session_switches(cwd))
        # The last-used model, for the new-session dialog's "last used" choice:
        # offered only when a record exists and the model still does (ADR 0027),
        # its provider open — a closed provider's model is no choice.
        last_id = int(state.db.get_setting("last_chat_model_id") or 0)
        last_model = db.get_model(last_id) if last_id >= 1 else None
        if last_model and not last_model["provider_enabled"]:
            last_model = None
        return {"cwd": cwd,
                "last_model": ({"id": last_model["id"], "label": model_label(last_model)}
                               if last_model else None),
                **{k: v for k, v in opts.items() if not k.startswith("_")}}

    @api.get("/sessions/{session_id}")
    def get_session(session_id: str):
        return _session(session_id)

    @api.get("/sessions/{session_id}/info")
    def session_info(session_id: str):
        """Facts about a session for the panel's info dialog: when it was made,
        how much work it has seen, and the system prompt its next turn gets."""
        session = db.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        tasks = db.all("SELECT id, mode, status, models, rounds, tool_calls, prompt_tokens, completion_tokens "
                       "FROM tasks WHERE session_id = ? ORDER BY created_at", (session_id,))
        by_tool: dict[str, int] = {}
        for row in db.all("SELECT e.data FROM events e JOIN tasks t ON t.id = e.task_id "
                          "WHERE t.session_id = ? AND e.type = 'tool_result'", (session_id,)):
            name = json.loads(row["data"]).get("name") or "?"
            by_tool[name] = by_tool.get(name, 0) + 1
        models: list[str] = []
        for t in tasks:
            for m in json.loads(t["models"]):
                if m not in models:
                    models.append(m)
        mode = tasks[-1]["mode"] if tasks else ("chat" if session["source"] == "chat" else "task")
        return {
            "id": session["id"], "title": session["title"], "cwd": session["cwd"], "source": session["source"],
            "caller": session["caller"], "created_at": session["created_at"], "updated_at": session["updated_at"],
            "mode": mode, "turns": len(tasks), "rounds": sum(t["rounds"] for t in tasks),
            "tool_calls": sum(t["tool_calls"] for t in tasks),
            "tool_calls_by_name": dict(sorted(by_tool.items(), key=lambda kv: (-kv[1], kv[0]))),
            "prompt_tokens": sum(t["prompt_tokens"] for t in tasks),
            "completion_tokens": sum(t["completion_tokens"] for t in tasks),
            "models": models,
            **state.agent.describe(session, mode),
        }

    @api.put("/sessions/{session_id}")
    def rename_session(session_id: str, body: SessionUpdateIn):
        current = db.get_session(session_id)
        if not current:
            raise HTTPException(404, "session not found")
        _not_integration(current)
        fields: dict[str, Any] = {}
        if body.title is not None:
            fields["title"] = body.title.strip()[:200]
        if body.marker is not None:
            # One emoji (possibly a multi-codepoint sequence), or '' for none.
            fields["marker"] = body.marker.strip()[:16]
        if body.flag is not None:
            if body.flag not in (*MARKS, ""):
                raise HTTPException(400, "flag must be in_progress, follow_up, done, cancelled or '' (clear)")
            fields["flag"] = body.flag or "cleared"
        if "model_id" in body.model_fields_set and "auto_order" in body.model_fields_set:
            raise HTTPException(400, "model_id and auto_order are exclusive")
        if body.random_model:
            # Draw now and pin (ADR 0033); the TUI's `/model random`.
            if "model_id" in body.model_fields_set or "auto_order" in body.model_fields_set:
                raise HTTPException(400, "random_model excludes model_id and auto_order")
            body = body.model_copy(update={"model_id": _draw_model()["id"], "random_model": None})
        if "model_id" in body.model_fields_set:
            # A positive id pins the session to that model; there is no sentinel.
            if not body.model_id or body.model_id < 1:
                raise HTTPException(400, "model_id must be a positive model id")
            if db.get_model(body.model_id) is None:
                raise HTTPException(400, "model not found")
            fields["model_id"] = body.model_id
            fields["auto_order"] = None
        elif "auto_order" in body.model_fields_set:
            if body.auto_order not in ("auto", *Scheduler.SORT_ORDERS):
                raise HTTPException(400, f"auto_order must be one of: auto, {', '.join(Scheduler.SORT_ORDERS)}")
            # "auto" stores NULL: the turn follows the system's model_sort_chat.
            fields["auto_order"] = body.auto_order if body.auto_order != "auto" else None
            fields["model_id"] = None
        if body.mcp is not None and body.system_mcp is None:
            body.system_mcp = body.mcp  # the legacy single switch maps to the system's
        switches = {k: v for k, v in (("project_mcp", body.project_mcp), ("system_mcp", body.system_mcp),
                                      ("skills", body.skills), ("system", body.system),
                                      ("schedules", body.schedules), ("tasks", body.tasks),
                                      ("bash_bg", body.bash_bg),
                                      ("modify_exec", body.modify_exec),
                                      ("vision", body.vision),
                                      ("image_gen", body.image_gen),
                                      ("video_gen", body.video_gen),
                                      ("memory", body.memory),
                                      ("max_steps", body.max_steps),
                                      ("skills_off", body.skills_off)) if v is not None}
        if "max_steps" in body.model_fields_set:
            # An explicit null clears the limit back to "follow the system
            # default" — the settings dialog's checkbox (ADR 0032) sends the
            # whole draft, so the field is always present; None must land too.
            switches["max_steps"] = body.max_steps
        if "timeout_s" in body.model_fields_set:
            # Like max_steps: an explicit null goes back to the chat setting.
            if body.timeout_s is not None and not (math.isfinite(body.timeout_s) and body.timeout_s >= 0):
                raise HTTPException(400, "timeout_s must be 0 (no limit) or a number of seconds")
            switches["timeout_s"] = body.timeout_s
        if "compaction_threshold" in body.model_fields_set:
            # Like max_steps: an explicit null goes back to the chat setting (ADR 0059).
            if body.compaction_threshold is not None:
                _check_threshold("compaction_threshold", body.compaction_threshold)
            switches["compaction_threshold"] = body.compaction_threshold
        if switches:
            before = session_options(current)
            merged = skills.options({**before, **switches})
            if merged != before:
                fields["options"] = json.dumps(merged, ensure_ascii=False)
                # The switches change the system prompt, so the session's stored
                # snapshot refreshes at once on the next turn (ADR 0110). Saving
                # the same values again leaves the snapshot alone.
                db.mark_prompt_snapshot_stale(session_id)
                # Generation switches are also project defaults: existing sessions
                # keep their own value, while a new session in this folder inherits it.
                gen = {k: merged[k] for k in ("image_gen", "video_gen") if k in switches}
                if gen:
                    project = db.get_project(current["cwd"])
                    try:
                        project_opts = json.loads(project["options"]) if project else {}
                    except (TypeError, ValueError):
                        project_opts = {}
                    project_opts.update(gen)
                    db.set_project_options(current["cwd"], json.dumps(project_opts, ensure_ascii=False))
        if fields:
            db.update_session(session_id, updated_at=current["updated_at"], **fields)
        return {"ok": True}

    @api.get("/sessions/{session_id}/paths")
    def session_paths(session_id: str):
        """Where this session's skills and MCP config come from, for the
        conversation settings dialog."""
        session = db.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        mcp_json = project_mcp.mcp_path(session["cwd"])
        root = project_mcp.repo_root(session["cwd"])
        return {
            "system_skills_dir": str(skills.system_skills_dir()),
            "project_root": project_mcp.repo_root(session["cwd"]),
            "project_skills_dirs": [os.path.join(root, d) for d in skills.SKILL_DIRS],
            "mcp_json": mcp_json,
            "mcp_json_exists": os.path.isfile(mcp_json),
        }

    @api.get("/sessions/{session_id}/skills")
    def session_skills(session_id: str):
        """The skills found for the session's working directory, each with
        whether this session can use it."""
        session = db.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        opts = session_options(session)
        off = skills.system_off(db)
        cached = skills.cached_skills(opts)
        discovered = cached if cached is not None else skills.discover(session["cwd"], opts["system"])
        return [{**s, "enabled": s["name"] not in opts["skills_off"]
                                  and not (s.get("system") and s["name"] in off)}
                for s in discovered]

    @api.post("/sessions/{session_id}/refresh")
    async def refresh_session(session_id: str):
        """Re-scan the project's skills and MCP config into this session's
        cache, and reconnect any changed project MCP servers."""
        session = db.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        opts = session_options(session)
        opts["_skills"] = skills.discover(session["cwd"], system=True,
                                           system_off=skills.system_off(db))
        opts["_project_mcp"] = project_mcp.load(session["cwd"])
        db.update_session(session_id, options=json.dumps(opts, ensure_ascii=False))
        # The refreshed cache can change the prompt, so the stored snapshot
        # refreshes at once on the next turn (ADR 0110).
        db.mark_prompt_snapshot_stale(session_id)
        if state.project_mcp is not None:
            try:
                await state.project_mcp.ensure(session["cwd"])
            except Exception:
                pass
        return {"ok": True, "options": opts}

    # -- scheduled tasks (ADR 0015): prompts that fire into this conversation --
    @api.get("/sessions/{session_id}/schedules")
    def list_schedules(session_id: str):
        _session(session_id)  # 404 for unknown or deleted sessions
        return {"items": sched.list_schedules(db, session_id)}

    @api.post("/sessions/{session_id}/schedules")
    def create_schedule(session_id: str, body: ScheduleIn):
        _session(session_id)
        try:
            row = sched.create_schedule(db, session_id, body.prompt, body.kind, body.cron,
                                        body.at, body.interval_s, body.enabled)
        except sched.ScheduleLimit as e:
            raise HTTPException(409, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return row

    @api.put("/schedules/{schedule_id}")
    def update_schedule(schedule_id: str, body: ScheduleUpdateIn):
        row = sched.set_schedule(db, schedule_id, body.enabled, body.prompt)
        if row is None:
            raise HTTPException(404, "schedule not found")
        return {"ok": True, "item": row}

    @api.delete("/schedules/{schedule_id}")
    def remove_schedule(schedule_id: str):
        if not sched.delete_schedule(db, schedule_id):
            raise HTTPException(404, "schedule not found")
        return {"ok": True}

    # -- activity (ADR 0034): what hangs on this conversation --------------------
    @api.get("/sessions/{session_id}/activity")
    def session_activity(session_id: str):
        _session(session_id)
        return activity.snapshot(db, state.tasks, session_id)

    @api.get("/sessions/{session_id}/shells/{bg_id}")
    def session_shell(session_id: str, bg_id: str):
        """One background shell with the tail of its output. Read-only: the
        model's own incremental query is not disturbed."""
        _session(session_id)
        info = bgshell.peek(session_id, bg_id)
        if info is None:
            raise HTTPException(404, "background shell not found")
        return info

    @api.post("/sessions/{session_id}/shells/{bg_id}/kill")
    async def kill_session_shell(session_id: str, bg_id: str):
        _session(session_id)
        info = await bgshell.kill(session_id, bg_id)
        if info is None:
            raise HTTPException(404, "background shell not found")
        return {"ok": True, "item": info}

    @api.delete("/sessions/{session_id}")
    async def delete_session(session_id: str):
        """Soft-delete: the session goes to the recycle bin, from where the
        panel can restore it."""
        session = _session(session_id)
        await state.tasks.delete_session(session_id)
        # The next message of its outside conversation starts a new session (ADR 0057).
        state.integrations.forget_session(session_id)
        # When no other live conversation works in the same repository, its
        # project MCP servers have no user left and their connections close.
        if state.project_mcp is not None:
            root = project_mcp.repo_root(session["cwd"])
            others = [s["cwd"] for s in db.all(
                "SELECT cwd FROM sessions WHERE deleted_at IS NULL AND id != ?", (session_id,))
                if project_mcp.repo_root(s["cwd"]) == root]
            if not others:
                try:
                    await state.project_mcp.release(root)
                except Exception:
                    pass
        return {"ok": True}

    @api.post("/sessions/{session_id}/restore")
    def restore_session(session_id: str):
        if not db.get_session(session_id):
            raise HTTPException(404, "session not found")
        db.restore_session(session_id)
        return {"ok": True}

    @api.delete("/trash/{session_id}")
    async def purge_session(session_id: str):
        """Remove a session from the recycle bin for good: its tasks and
        traces go with it. Only sessions already in the bin can be purged."""
        session = db.get_session(session_id)
        if not session or not session["deleted_at"]:
            raise HTTPException(404, "session not in the recycle bin")
        await state.tasks.delete_session(session_id)
        db.purge_session(session_id)
        return {"ok": True}

    # -- archives (ADR 0067) -------------------------------------------------
    # Read-only: the panel lists what the hard deletions kept, the retention
    # clears the expired ones; there is no manual delete and no restore.
    @api.get("/archives")
    def list_archives(limit: int = 20, offset: int = 0):
        return {"total": db.count_archived(), "items": db.list_archived(limit, offset)}

    @api.get("/archives/{session_id}")
    def get_archive(session_id: str):
        row = db.get_archived(session_id)
        if row is None:
            raise HTTPException(404, "archive not found")
        return row

    def _check_images(session_id: str, ids: list[str]) -> list[str]:
        """The rules a message with images has to pass before it is queued (ADR 0053):
        at most five known images, the session's image switch on, and a model
        that takes images to answer it — the pinned one, or any enabled one."""
        session = db.get_session(session_id)
        if not session or session["deleted_at"]:
            raise HTTPException(404, "session not found")
        ids = list(dict.fromkeys(ids))
        if len(ids) > attachments.MAX_PER_MESSAGE:
            raise HTTPException(400, f"a message may carry at most {attachments.MAX_PER_MESSAGE} images")
        for image_id in ids:
            if state.agent.store.get(image_id) is None:
                raise HTTPException(400, f"image {image_id} is not known or has expired; add it again")
        if not session_options(session).get("vision"):
            raise HTTPException(400, "images are off in this session: turn on its image switch first")
        if session["model_id"]:
            model = db.get_model(int(session["model_id"]))
            if model is not None and not model.get("vision"):
                raise HTTPException(400, f"the pinned model {model_label(model)} does not take images")
        elif not state.scheduler.has_vision():
            raise HTTPException(400, "no enabled model takes images: tick \"takes images\" on a model first")
        return ids

    def _not_integration(session: dict | None) -> None:
        """An integration session only shows in the panel (ADR 0057): its
        messages come through the integration API and its settings from the
        integration settings."""
        if session and session.get("ext_source"):
            raise HTTPException(409, "this is an integration session: it takes messages only through "
                                     "the integration API and follows the integration settings")

    @api.post("/sessions/{session_id}/messages")
    async def send_message(session_id: str, body: MessageIn):
        _not_integration(db.get_session(session_id))
        if not body.text.strip():
            if body.attachments:
                raise HTTPException(400, "a message with images needs text too")
            raise HTTPException(400, "the message is empty")
        ids = _check_images(session_id, body.attachments) if body.attachments else []
        try:
            task_id = state.tasks.send(session_id, body.text.strip(), caller=body.caller.strip() or "panel",
                                       interrupt=body.interrupt, attachments=ids)
        except LookupError as e:
            raise HTTPException(404, str(e)) from e
        # A person's message clears any mark, follow-up and in progress too; a
        # scheduled message (which does not come this way) leaves those (ADR 0056).
        db.clear_flag(session_id)
        # waiting: an earlier turn is still going, so this message starts when that one ends
        return {"task_id": task_id, "waiting": state.tasks.is_waiting(task_id)}

    # -- images (ADR 0053) ----------------------------------------------------
    @api.post("/attachments")
    async def upload_attachment(file: UploadFile = File(...)):
        """One image, already shrunk by the client: kept by content, its id is
        the file name. A write like any other: it needs an access token."""
        data = await file.read(attachments.MAX_BYTES + 1)
        try:
            row = await asyncio.to_thread(state.agent.store.save, data)
        except attachments.ImageError as e:
            raise HTTPException(e.status, str(e)) from None
        return {"id": row["id"], "mime": row["mime"], "width": row["width"], "height": row["height"],
                "bytes": row["bytes"]}

    @api.get("/attachments/{image_id}")
    def get_attachment(image_id: str):
        """The image itself, for the panel's thumbnails. A read: no token."""
        row = state.agent.store.get(image_id)
        if row is None:
            raise HTTPException(404, "image not found")
        return FileResponse(state.agent.store.path(image_id), media_type=row["mime"],
                            headers={"Cache-Control": "private, max-age=86400, immutable"})

    # -- 语音输入的本机识别（ADR 0060） -------------------------------------------
    @api.post("/asr")
    async def recognize_speech(file: UploadFile = File(...)):
        """上传一段 WAV，返回识别出的文字；录音识别完就丢，不保存。写操作，要令牌。"""
        data = await file.read(asr.MAX_BYTES + 1)
        try:
            text = await state.asr.transcribe(data)
        except asr.AsrError as e:
            raise HTTPException(400, str(e)) from None
        return {"text": text}

    @api.post("/asr/warm")
    def warm_speech():
        """录音一开始就预热识别器，把加载时间藏在说话的那几秒里。"""
        return {"warming": state.asr.warm(), "asr": state.asr.status()}

    @api.post("/asr/download")
    def download_speech_model():
        """面板上的「重试」：模型不在、也没在下载时重新开始后台下载。"""
        return {"started": state.asr.start_download(), "asr": state.asr.status()}

    @api.post("/sessions/{session_id}/compact")
    async def compact_session(session_id: str, body: CompactIn | None = None):
        """Replace the session's history by a progress summary. It is a turn of
        the session: it waits behind a turn in progress and shows in the trace."""
        body = body or CompactIn()
        session = db.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        _not_integration(session)
        if json.loads(session["messages"]) == [] and not db.one(
                "SELECT 1 AS x FROM tasks WHERE session_id = ? AND status IN ('queued', 'running') LIMIT 1",
                (session_id,)):
            raise HTTPException(409, "nothing to compact: this session has no history yet")
        task_id = state.tasks.compact(session_id, body.instructions.strip(), caller=body.caller.strip() or "panel")
        return {"task_id": task_id, "waiting": state.tasks.is_waiting(task_id)}

    @api.get("/sessions/{session_id}/stream")
    def stream_session(session_id: str, after: int = 0, limit: int = 500):
        _session(session_id)
        return _sse(session_id, db.list_session_events(session_id, after, limit))

    # -- 接入会话查看器按页取轮次概要（ADR 0069） ------------------------------
    def _turn_brief(row: dict, counts: dict) -> dict:
        """一轮收起时要显示的东西：消息、状态、时间、模型、步数与工具调用数、
        成功时的最终结果、失败原因、轮换与压缩次数；压缩轮另带压缩前后的 token 数。
        进展详情（事件）不在这里，展开时另取。"""
        compact = row["mode"] == "compact"
        brief = {k: row[k] for k in ("id", "mode", "status", "instruction", "created_at", "started_at",
                                     "finished_at", "rounds", "tool_calls", "error",
                                     "context_tokens", "context_window")}
        brief["models"] = json.loads(row["models"])
        brief["attachments"] = _attachments_out(row.get("attachments"))
        # 成功结果、超限结论和生成的结论都能在收起的轮次下直接看到，状态一律是库里的原状态
        # （ADR 0103）；压缩轮的结果是进展摘要，展开后能看到
        brief["result"] = row["result"] if (row.get("result") and not compact) else None
        brief["switches"] = counts.get("switches", 0)
        # 压缩轮自己的那次压缩不算「这一轮里自动压缩过」
        brief["compactions"] = 0 if compact else counts.get("compactions", 0)
        if compact:
            brief["compaction"] = counts.get("compaction")
        if row["status"] == "queued" and row["id"] in state.tasks.queue:
            brief["queue_position"] = list(state.tasks.queue).index(row["id"]) + 1
        return brief

    @api.get("/sessions/{session_id}/turns")
    def list_turns(session_id: str, before: str = "", limit: int = 50, start: str = Query("", alias="from")):
        """按页取会话的轮次概要，从旧到新：不带游标是最近 `limit` 轮，`before` 往前翻页，
        `from` 取某一轮和之后的全部（实时补拉）。`last_event_id` 是订阅事件流的起点。"""
        # 先读事件编号再取轮次：两次读取之间写入的事件会由事件流补上，不会漏
        last_event_id = db.latest_event_id()
        session = db.get_session(session_id)
        if not session or session["deleted_at"]:
            raise HTTPException(404, "session not found")
        got = db.list_turns(session_id, before=before.strip(), start=start.strip(), limit=limit)
        if got is None:
            raise HTTPException(404, "turn not found in this session")
        rows, remaining = got
        counts = db.turn_event_counts([r["id"] for r in rows])
        return {
            "items": [_turn_brief(r, counts.get(r["id"], {})) for r in rows],
            "remaining": remaining,
            "last_event_id": last_event_id,
            "session": {k: session[k] for k in ("id", "title", "cwd", "source", "ext_source")},
        }

    # -- choosing a working directory --------------------------------------------
    @api.get("/fs/dirs")
    def list_dirs(path: str = ""):
        """Sub-directories of `path` for the working-directory picker. An empty
        path means the home directory; on Windows the path "/" lists the drives."""
        if os.name == "nt" and path == "/":
            drives = [f"{c}:\\" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if os.path.isdir(f"{c}:\\")]
            return {"path": "/", "parent": None, "dirs": [{"name": d, "path": d} for d in drives]}
        full = os.path.abspath(os.path.expanduser(path or "~"))
        if not os.path.isdir(full):
            raise HTTPException(400, f"not a directory: {full}")
        try:
            names = sorted((e.name for e in os.scandir(full) if e.is_dir()), key=str.lower)
        except OSError as e:
            raise HTTPException(400, f"cannot list {full}: {e.strerror or e}") from e
        parent = os.path.dirname(full)
        if parent == full:  # a root: on Windows go up to the drive list
            parent = "/" if os.name == "nt" else None
        return {"path": full, "parent": parent,
                "dirs": [{"name": n, "path": os.path.join(full, n)} for n in names]}

    @api.get("/fs/recent")
    def recent_dirs():
        rows = db.all("SELECT cwd, MAX(updated_at) AS t FROM sessions WHERE deleted_at IS NULL GROUP BY cwd ORDER BY t DESC LIMIT 8")
        return [r["cwd"] for r in rows if os.path.isdir(r["cwd"])]

    # -- memory (ADR 0054) ---------------------------------------------
    # The memory DB's entries, for the panel's Memory page.
    # Reads are open like every other read; writes need the access token
    # (the middleware).
    mem = state.agent.memory

    def _entries_out(rows: list[dict]) -> list[dict]:
        """Each entry with its session's title, source and
        whether that session is still there (out of the trash), so the panel
        links it or says it is gone. An entry written by an AgentTask belongs
        to that task's own session, which the chat view does not open:
        `task_id` names the task to link to instead."""
        ids = sorted({r["session_id"] for r in rows if r.get("session_id")})
        sessions, tasks = {}, {}
        if ids:
            marks = ", ".join("?" * len(ids))
            sessions = {r["id"]: r for r in db.all(
                f"SELECT id, title, source, deleted_at FROM sessions WHERE id IN ({marks})", ids)}
            tasks = {r["session_id"]: r["id"] for r in db.all(
                f"SELECT session_id, id FROM tasks WHERE session_id IN ({marks}) ORDER BY created_at DESC", ids)}
        out = []
        for r in rows:
            found = sessions.get(r.get("session_id") or "") or {}
            source = found.get("source") or ""
            out.append({**r, "session_title": found.get("title") or "", "session_source": source,
                        "session_exists": bool(found and found.get("deleted_at") is None),
                        "task_id": tasks.get(r.get("session_id")) if found and source != "chat" else None})
        return out

    @api.get("/memory/info")
    def memory_info():
        return mem.info()

    @api.get("/memory/entries")
    def list_memory_entries(q: str = "", folder_name: str = "", session_id: str = "", limit: int = 50, offset: int = 0):
        try:
            total, rows = mem.search(q, folder_name, session_id, max(1, min(limit, 200)), max(0, offset))
        except MemoryInputError as e:
            raise HTTPException(400, str(e))
        return {"total": total, "items": _entries_out(rows), "folder_names": mem.folder_names()}

    @api.post("/memory/entries")
    def create_memory_entry(body: MemoryEntryIn):
        try:
            row = mem.create(body.content, body.keywords, body.folder_name)
        except MemoryInputError as e:
            raise HTTPException(400, str(e))
        return _entries_out([row])[0]

    @api.put("/memory/entries/{entry_id}")
    def update_memory_entry(entry_id: int, body: MemoryEntryIn):
        if mem.get(entry_id) is None:
            raise HTTPException(404, f"no memory entry #{entry_id}")
        try:
            row = mem.update(entry_id, body.content, body.keywords, body.folder_name)
        except MemoryInputError as e:
            raise HTTPException(400, str(e))
        return _entries_out([row])[0]

    @api.post("/memory/entries/delete")
    def delete_memory_entries(body: MemoryDeleteIn):
        return {"deleted": len(mem.delete(body.ids))}

    # -- operation guidance (ADR 0110) ---------------------------------------
    # The standing instructions injected into the prompt, another kind of
    # memory under the same switch. The model only adds entries (a full list
    # evicts the smallest id itself); here the panel gets all three, delete
    # and edit included.
    @api.get("/memory/guidance")
    def list_guidance():
        return {"items": mem.guidance_list(), "updated_at": mem.guidance_rev(),
                "max_entries": GUIDANCE_MAX_ENTRIES, "max_chars": GUIDANCE_MAX_CHARS}

    @api.post("/memory/guidance")
    def create_guidance(body: GuidanceIn):
        try:
            return mem.guidance_add(body.text)
        except MemoryInputError as e:
            raise HTTPException(400, str(e))

    @api.put("/memory/guidance/{guidance_id}")
    def update_guidance(guidance_id: int, body: GuidanceIn):
        if mem.guidance_get(guidance_id) is None:
            raise HTTPException(404, f"no guidance entry #{guidance_id}")
        try:
            return mem.guidance_update(guidance_id, body.text)
        except MemoryInputError as e:
            raise HTTPException(400, str(e))

    @api.post("/memory/guidance/delete")
    def delete_guidance_entries(body: MemoryDeleteIn):
        return {"deleted": len(mem.guidance_delete(body.ids))}

    # -- tasks ---------------------------------------------------------------
    # The panel lists and filters tasks by their stored status: a generated
    # conclusion never changes it and has no status of its own (ADR 0101, 0103).

    @api.get("/tasks")
    def list_tasks(status: str = "", q: str = "", limit: int = 50, offset: int = 0):
        """Tasks submitted over MCP. Chat turns are tasks too, but they are shown in their sessions."""
        where, params = ["mode = 'task'"], []
        if status:
            where.append("status = ?")
            params.append(status)
        for word in q.split():  # every word must appear somewhere in the task
            where.append("(instruction LIKE ? OR id LIKE ? OR caller LIKE ? OR cwd LIKE ? "
                         "OR IFNULL(result, '') LIKE ? OR IFNULL(error, '') LIKE ?)")
            params += [f"%{word}%"] * 6
        clause = "WHERE " + " AND ".join(where)
        total = db.one(f"SELECT COUNT(*) AS n FROM tasks {clause}", params)["n"]
        rows = db.all(
            f"SELECT id, substr(instruction, 1, 300) AS instruction, cwd, caller, status, created_at, "
            f"started_at, finished_at, models, rounds, tool_calls, prompt_tokens, completion_tokens, timeout_s, gen_ms, context_tokens, context_window "
            f"FROM tasks {clause} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            [*params, max(1, min(limit, 200)), max(0, offset)],
        )
        for r in rows:
            r["models"] = json.loads(r["models"])
        counts = {r["status"]: r["n"] for r in db.all(
            "SELECT status, COUNT(*) AS n FROM tasks WHERE mode = 'task' GROUP BY status")}
        return {"total": total, "items": rows, "counts": counts, "default_timeout_s": db.get_setting("task_timeout_s")}

    def _stats_payload(start: str = "", end: str = "", model: str = "", date: str = "") -> dict:
        """Model usage by date, by model, and by both, with the totals. A `date`
        stands for that whole day on its own."""
        if date:
            start = end = date
        currency = prices.currency(db)
        try:
            # one pass for the three groupings; costs in the chosen currency,
            # each day at its own price and dollar rate (ADR 0105)
            views = db.stats_views(start or None, end or None, model or None, currency)
        except ValueError as e:
            raise HTTPException(400, f"bad date filter: {e}") from e
        items = views["items"]
        total = {key: sum(r[key] for r in items)
                 for key in ("prompt_tokens", "completion_tokens", "total_tokens", "calls",
                             "gen_ms", "timed_tokens", "exchanges")}
        # the estimated bill: None when nothing in range has a price
        costs = [r["cost"] for r in items if r["cost"] is not None]
        total["cost"] = sum(costs) if costs else None
        return {**views, "total": total, "currency": currency}

    @api.post("/stats/provider-costs")
    async def sync_provider_costs():
        """Read Magpie's request log now (ADR 0105), as the stats page's refresh
        does; the service also reads it every few minutes on its own. A long
        first read is not waited for past a few seconds: it carries on in the
        background, and the page shows what is in so far (`done` false)."""
        job = asyncio.ensure_future(state.magpie.sync_now())
        try:
            return {"rows": await asyncio.wait_for(asyncio.shield(job), PROVIDER_COSTS_WAIT_S), "done": True}
        except asyncio.TimeoutError:
            job.add_done_callback(lambda j: j.cancelled() or j.exception())  # retrieved: no warning
            return {"rows": 0, "done": False}

    @api.get("/stats")
    @api.get("/usage")
    def get_stats(start: str = "", end: str = "", model: str = "", date: str = ""):
        return _stats_payload(start, end, model, date)

    @api.get("/stats/{date}")
    @api.get("/usage/{date}")
    def get_stats_date(date: str, model: str = ""):
        return _stats_payload(date=date, model=model)

    @api.get("/tasks/prompt-preview")
    def task_prompt_preview():
        """The prompt an AgentTask would get under the settings of right now,
        with what the caller decides left as variables (ADR 0033, 0035)."""
        out = state.agent.preview_task()
        out["user_message"] = "{instruction}"
        out["prerequisites"] = prerequisite_results([("{index}", "{receipt}", "{prerequisite_result}")]).lstrip("\n")
        out["variables"] += ["{instruction}", "{index}", "{receipt}", "{prerequisite_result}"]
        return out

    @api.post("/tasks")
    async def create_task(body: TaskIn):
        """A task created in the panel: same thing as an MCP submit, by a person."""
        instruction = body.instruction.strip()
        cwd = os.path.abspath(os.path.expanduser(local_cwd(body.cwd.strip()))) if body.cwd.strip() else ""
        if not instruction:
            raise HTTPException(400, "the instruction is empty")
        if not os.path.isdir(cwd):
            raise HTTPException(400, f"not a directory: {cwd or '(empty)'}")
        if body.timeout_s is not None and body.timeout_s <= 0:
            raise HTTPException(400, "the time limit must be greater than 0")
        return {"id": state.tasks.submit(instruction, cwd, "panel", body.timeout_s, source="panel")}

    def _task(task_id: str) -> dict:
        task = state.tasks.get(task_id)
        if not task:
            raise HTTPException(404, "task not found")
        task["models"] = json.loads(task["models"])
        task["attachments"] = _attachments_out(task.get("attachments"))  # as the session detail gives them
        return task

    @api.get("/tasks/{task_id}")
    def get_task(task_id: str):
        return _task(task_id)

    @api.get("/tasks/{task_id}/events")
    def get_events(task_id: str, after: int = 0):
        _task(task_id)
        return db.list_events(task_id, after)

    @api.delete("/tasks/{task_id}")
    async def withdraw_task(task_id: str):
        """Take back a chat message that has not started yet; it is removed."""
        _task(task_id)
        task = state.tasks.withdraw(task_id)
        if task is None:
            raise HTTPException(409, "only a chat message that has not started can be taken back")
        return {"ok": True, "text": task["instruction"]}

    @api.post("/tasks/{task_id}/interrupt")
    async def interrupt_task(task_id: str):
        """Let a waiting chat message cut in: the turn in progress is stopped
        and this message starts next, ahead of the others waiting (ADR 0036)."""
        _task(task_id)
        try:
            state.tasks.interrupt(task_id)
        except TurnNotInterruptible as e:
            raise HTTPException(409, str(e)) from e
        return {"ok": True}

    @api.post("/tasks/{task_id}/cancel")
    async def cancel_task(task_id: str):
        _task(task_id)
        state.tasks.cancel(task_id)
        return {"ok": True}

    def _sse(key: str, backlog: list[dict]) -> StreamingResponse:
        async def gen():
            q = state.tasks.subscribe(key)
            try:
                last = 0
                for ev in backlog:
                    last = ev["id"]
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                # Marker after the replay: a subscriber that needs the whole
                # history on screen at once (the chat hides it behind a
                # loading state) waits for this before showing anything.
                yield 'data: {"type": "caught_up"}\n\n'
                while True:
                    try:
                        ev = await asyncio.wait_for(q.get(), 15)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    if ev["id"] is None:  # streamed text, not stored
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    elif ev["id"] > last:
                        last = ev["id"]
                        yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            finally:
                state.tasks.unsubscribe(key, q)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @api.get("/tasks/{task_id}/stream")
    def stream_task(task_id: str, after: int = 0):
        _task(task_id)
        return _sse(task_id, db.list_events(task_id, after))

    @api.get("/stream")
    def stream_all():
        """Status changes of every task, so the task list can refresh itself."""
        return _sse("*", [])

    # -- providers -----------------------------------------------------------
    def _check_provider_protocol(raw: str) -> str:
        proto = (raw or "chat_completions").strip().lower()
        if proto not in llm.API_PROTOCOLS:
            raise HTTPException(400, f"api_protocol must be one of {', '.join(llm.API_PROTOCOLS)}")
        return proto

    def _provider_out(p: dict) -> dict:
        p = dict(p)
        p["api_key"] = mask(p["api_key"])
        p["api_protocol"] = p.get("api_protocol") or "chat_completions"
        p["enabled"] = bool(p["enabled"])
        return p

    @api.get("/providers")
    def list_providers():
        return [_provider_out(p) for p in db.list_providers()]

    @api.post("/providers")
    def create_provider(body: ProviderIn):
        proto = _check_provider_protocol(body.api_protocol)
        cur = db.execute(
            "INSERT INTO providers(name, base_url, api_key, api_key_env, api_protocol, enabled) "
            "VALUES(?, ?, ?, ?, ?, ?)",
            (body.name.strip(), body.base_url.strip(), keep_or_replace(body.api_key, ""),
             body.api_key_env.strip(), proto, int(body.enabled)),
        )
        return {"id": cur.lastrowid}

    @api.put("/providers/{pid}")
    def update_provider(pid: int, body: ProviderIn):
        old = db.one("SELECT * FROM providers WHERE id = ?", (pid,))
        if not old:
            raise HTTPException(404, "provider not found")
        proto = _check_provider_protocol(body.api_protocol)
        db.execute(
            "UPDATE providers SET name = ?, base_url = ?, api_key = ?, api_key_env = ?, "
            "api_protocol = ?, enabled = ? WHERE id = ?",
            (body.name.strip(), body.base_url.strip(), keep_or_replace(body.api_key, old["api_key"]),
             body.api_key_env.strip(), proto, int(body.enabled), pid),
        )
        # A renamed provider renames its models' usage labels: their prices
        # follow from today (ADR 0105).
        for row in db.all("SELECT id FROM models WHERE provider_id = ?", (pid,)):
            prices.sync(db, row["id"])
        return {"ok": True}

    @api.delete("/providers/{pid}")
    def delete_provider(pid: int):
        db.execute("DELETE FROM providers WHERE id = ?", (pid,))
        return {"ok": True}

    @api.get("/providers/{pid}/models")
    async def provider_models(pid: int):
        """The model IDs the provider itself offers, from its /v1/models endpoint.

        The panel uses this to offer a pick list next to the Model ID field,
        so a new model does not have to be typed by hand. Providers follow the
        OpenAI listing shape {"data": [{"id": ...}, ...]}; anything that does
        not match comes back as an error the panel can show.
        """
        p = db.one("SELECT * FROM providers WHERE id = ?", (pid,))
        if not p:
            raise HTTPException(404, "provider not found")
        headers = {}
        key = llm.resolve_api_key(p)
        if key:
            headers["Authorization"] = f"Bearer {key}"
            if (p.get("api_protocol") or "") == "anthropic":
                headers["x-api-key"] = key
                headers["anthropic-version"] = llm.ANTHROPIC_VERSION
        base = p["base_url"].rstrip("/")
        url = base + "/models"
        try:
            resp = await llm.get_through_outlets(url, headers)
            if resp.status_code == 404 and not urlsplit(base).path.rstrip("/"):
                alt_url = base + "/v1/models"
                alt_resp = await llm.get_through_outlets(alt_url, headers)
                if alt_resp.status_code == 200:
                    url, resp = alt_url, alt_resp
        except httpx.HTTPError as e:
            raise HTTPException(502, f"network error: {type(e).__name__}: {e} (GET {url})")
        if resp.status_code != 200:
            raise HTTPException(502, f"HTTP {resp.status_code}: {resp.text[:200]} (GET {url})")
        try:
            data = resp.json().get("data") or []
        except ValueError:
            raise HTTPException(502, "the provider answered, but not with a model list")
        ids = sorted({m["id"] for m in data if isinstance(m, dict) and m.get("id")})
        return {"models": ids}

    # -- generation services (ADR 0091) --------------------------------------
    # Two global cards, one row each, separate from providers/models. The key
    # never leaves this module: GET reports only whether one is saved. The test
    # reads the key and makes an outbound request, so it is a POST and there is
    # no automatic probe on page load.
    def _generation_saved(kind: str) -> dict:
        if kind not in GEN_KINDS:
            raise HTTPException(404, "unknown generation kind")
        return db.get_generation_service(kind)

    def _generation_out(row: dict) -> dict:
        out = dict(row)
        out["api_key_set"] = bool(out.pop("api_key", ""))
        out["configured"] = bool(out["base_url"].strip())
        return out

    def _generation_number(raw: Any, old: float, name: str, maximum: float) -> float:
        if raw is None:
            value = old
        else:
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise HTTPException(400, f"{name} must be a number")
        if not math.isfinite(value) or value <= 0 or value > maximum:
            raise HTTPException(400, f"{name} must be a positive number no greater than {maximum:g}")
        return value

    def _generation_merge(body: GenerationServiceIn, saved: dict) -> dict:
        # A field left out keeps its saved value; an explicit empty string
        # clears it (except the key, which empty always means 'unchanged').
        def field(name: str) -> Any:
            value = getattr(body, name)
            return saved[name] if value is None else value

        cfg = dict(saved)
        cfg["protocol"] = str(field("protocol") or saved["protocol"]).strip()
        cfg["base_url"] = str(field("base_url") or "").strip()
        cfg["model"] = str(field("model") or "").strip()
        cfg["size"] = str(field("size") or "").strip()
        cfg["workflow_template"] = str(field("workflow_template") or "")
        cfg["body_template"] = str(field("body_template") or "")
        cfg["timeout_s"] = _generation_number(field("timeout_s"), saved["timeout_s"], "timeout_s", 86400)
        count = _generation_number(field("batch_size"), saved["batch_size"], "batch_size", 100)
        if count != int(count):
            raise HTTPException(400, "batch_size must be a whole number")
        cfg["batch_size"] = int(count)
        # An empty key from the panel means 'keep the saved one'; there is no
        # way to clear it short of replacing the whole database row.
        cfg["api_key"] = keep_or_replace(body.api_key.strip() or None, saved["api_key"])
        return cfg

    def _generation_check(cfg: dict) -> None:
        if cfg["protocol"] not in GEN_PROTOCOLS:
            raise HTTPException(400, f"protocol must be one of {', '.join(GEN_PROTOCOLS)}")
        if not cfg["base_url"]:
            raise HTTPException(400, "base_url must not be empty (地址不能为空)")

    async def _generation_probe(cfg: dict) -> dict:
        """One cheap GET for this protocol. Failure is an answer, not an error:
        the panel marks this one card and keeps everything the user typed."""
        base = cfg["base_url"].rstrip("/")
        key = cfg["api_key"]
        started = time.monotonic()
        if cfg["protocol"] == "openai":
            url = base + "/models"
            headers = {"Authorization": f"Bearer {key}"} if key else {}
        elif cfg["protocol"] == "comfyui":
            url = base + "/system_stats"
            headers = {}
        else:
            parts = [p.strip() for p in cfg["model"].split("/", 1)]
            if len(parts) != 2 or not all(parts):
                raise HTTPException(400, "model must be provider/model for comfy_router")
            provider, name = (quote(p, safe="") for p in parts)
            url = f"{base}/v2/models/{provider}/{name}"
            headers = {"X-API-Key": key} if key else {}
        # Only the path is shown in a failure: a base URL may carry userinfo
        # or a query token, and no key may come back from this endpoint.
        shown = urlsplit(url)
        shown_url = urlunsplit((shown.scheme, shown.netloc.split("@")[-1], shown.path, "", ""))
        try:
            resp = await llm.get_through_outlets(url, headers, timeout=GEN_PROBE_TIMEOUT_S)
        except httpx.TimeoutException:
            return {"ok": False, "latency_ms": int((time.monotonic() - started) * 1000),
                    "error": f"timed out after {GEN_PROBE_TIMEOUT_S:g}s (GET {shown_url})"}
        except httpx.HTTPError as e:
            return {"ok": False, "latency_ms": int((time.monotonic() - started) * 1000),
                    "error": f"cannot reach the service: {type(e).__name__}: {shown_url}"}
        latency = int((time.monotonic() - started) * 1000)
        if resp.status_code != 200:
            return {"ok": False, "latency_ms": latency,
                    "error": f"HTTP {resp.status_code} {resp.reason_phrase or ''} (GET {shown_url})".strip()}
        return {"ok": True, "latency_ms": latency}

    @api.get("/generation")
    def list_generation_services():
        return [_generation_out(_generation_saved(kind)) for kind in GEN_KINDS]

    @api.put("/generation/{kind}")
    def save_generation_service(kind: str, body: GenerationServiceIn):
        saved = _generation_saved(kind)
        cfg = _generation_merge(body, saved)
        _generation_check(cfg)
        db.save_generation_service(kind, cfg)
        return _generation_out(db.get_generation_service(kind))

    @api.post("/generation/{kind}/test")
    async def test_generation_service(kind: str, body: GenerationServiceIn | None = None):
        """Probe the saved card, or the draft sent by the panel, once. An
        omitted field uses the saved value; a blank key keeps the saved key."""
        saved = _generation_saved(kind)
        cfg = _generation_merge(body or GenerationServiceIn(), saved)
        _generation_check(cfg)
        return await _generation_probe(cfg)

    # -- models --------------------------------------------------------------
    def _model_out(m: dict, money: "prices.Money") -> dict:
        now = time.time()
        return {
            "id": m["id"], "provider_id": m["provider_id"], "provider_name": m["provider_name"],
            "model": m["model"], "label": m["label"], "tier": m["tier"], "context_window": m["context_window"],
            "max_output_tokens": m["max_output_tokens"], "concurrency": m["concurrency"],
            "effort_param": m["effort_param"], "effort_value": m["effort_value"],
            "vision": bool(m.get("vision")),
            "api_protocol": m.get("api_protocol") or "",
            "provider_api_protocol": m.get("provider_api_protocol") or "chat_completions",
            "cache_strategy": m.get("cache_strategy") or "auto",
            "first_token_timeout_s": m.get("first_token_timeout_s"),
            "idle_timeout_s": m.get("idle_timeout_s"),
            "enabled": bool(m["enabled"]),
            "provider_enabled": bool(m["provider_enabled"]),
            "cooldown_until": m["cooldown_until"] if m["cooldown_until"] > now else 0,
            "last_error": m["last_error"],
            # per million tokens in the chosen currency (ADR 0105); None: not set
            "price_input": money.shown(m.get("price_input")), "price_output": money.shown(m.get("price_output")),
            "price_cache": money.shown(m.get("price_cache")),
        }

    @api.get("/models")
    def list_models():
        money = prices.Money(db)  # the currency, read once for the list
        return [_model_out(m, money) for m in db.list_models()]

    def _check_model(body: ModelIn) -> None:
        if not db.one("SELECT id FROM providers WHERE id = ?", (body.provider_id,)):
            raise HTTPException(400, "provider not found")
        if not 1 <= body.tier <= 99:
            raise HTTPException(400, "tier must be between 1 and 99")
        if body.context_window <= 0:
            raise HTTPException(400, "context_window must be a positive number of tokens")
        if body.concurrency < 0:
            raise HTTPException(400, "concurrency must be 0 (no limit) or greater")
        param = body.effort_param.strip()
        if param and param not in EFFORT_PARAMS:
            raise HTTPException(400, f"unknown thinking-strength parameter: {param}")
        if param and body.effort_value.strip() not in EFFORT_PARAMS[param]:
            raise HTTPException(400, f"effort_value must be one of {', '.join(EFFORT_PARAMS[param])}")
        if not param:
            body.effort_param, body.effort_value = "", ""
        mproto = (body.api_protocol or "").strip().lower()
        if mproto and mproto not in llm.API_PROTOCOLS:
            raise HTTPException(400, f"api_protocol must be empty or one of {', '.join(llm.API_PROTOCOLS)}")
        body.api_protocol = mproto
        strategy = (body.cache_strategy or "auto").strip().lower()
        if strategy not in llm.CACHE_STRATEGIES:
            raise HTTPException(400, f"cache_strategy must be one of {', '.join(llm.CACHE_STRATEGIES)}")
        body.cache_strategy = strategy
        for key in ("first_token_timeout_s", "idle_timeout_s"):
            val = getattr(body, key)
            if val is not None and (not math.isfinite(val) or val <= 0):
                raise HTTPException(400, f"{key} must be greater than 0")
        try:
            body.price_input, body.price_output, body.price_cache = prices.check(body.model_dump())
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        provider = db.one("SELECT name FROM providers WHERE id = ?", (body.provider_id,))
        if prices.is_magpie(provider["name"]):
            # Magpie prices every call itself: its models keep no price here (ADR 0105)
            body.price_input = body.price_output = body.price_cache = None
        # typed in the chosen currency, stored in yuan (ADR 0105)
        money = prices.Money(db)
        body.price_input, body.price_output, body.price_cache = (
            money.stored(body.price_input), money.stored(body.price_output), money.stored(body.price_cache))

    @api.post("/models")
    def create_model(body: ModelIn):
        _check_model(body)
        cur = db.execute(
            "INSERT INTO models(provider_id, model, label, tier, context_window, max_output_tokens, "
            "concurrency, effort_param, effort_value, vision, api_protocol, cache_strategy, "
            "first_token_timeout_s, idle_timeout_s, enabled, price_input, price_output, price_cache) "
            "VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (body.provider_id, body.model.strip(), body.label.strip()[:40], body.tier, body.context_window,
             body.max_output_tokens or None, body.concurrency,
             body.effort_param.strip(), body.effort_value.strip(), int(body.vision), body.api_protocol,
             body.cache_strategy, body.first_token_timeout_s, body.idle_timeout_s,
             int(body.enabled), body.price_input, body.price_output, body.price_cache),
        )
        prices.sync(db, cur.lastrowid)  # the price of today, for the bill (ADR 0105)
        return {"id": cur.lastrowid}

    @api.get("/models/price-guess")
    def model_price_guess(model: str = ""):
        """The built-in default price table's match for a model ID, which the
        model dialog fills its price boxes from (ADR 0105); {} when none."""
        found = prices.guess(model.strip())
        if not found:
            return {}
        money = prices.Money(db)
        return {**found, **{key: money.shown(found[key]) for key in prices.FIELDS}, "currency": money.currency}

    @api.put("/models/{mid}")
    def update_model(mid: int, body: ModelIn):
        _check_model(body)
        # A price shown in dollars comes back rounded: within a hair of what is
        # stored, it is the stored price, not a change (ADR 0105).
        old = db.one("SELECT price_input, price_output, price_cache FROM models WHERE id = ?", (mid,)) or {}
        for key in ("price_input", "price_output", "price_cache"):
            new, was = getattr(body, key), old.get(key)
            if new is not None and was is not None and abs(new - was) <= 1e-5:
                setattr(body, key, was)
        db.execute(
            "UPDATE models SET provider_id = ?, model = ?, label = ?, tier = ?, context_window = ?, "
            "max_output_tokens = ?, concurrency = ?, effort_param = ?, effort_value = ?, vision = ?, "
            "api_protocol = ?, cache_strategy = ?, first_token_timeout_s = ?, idle_timeout_s = ?, enabled = ?, "
            "price_input = ?, price_output = ?, price_cache = ? WHERE id = ?",
            (body.provider_id, body.model.strip(), body.label.strip()[:40], body.tier, body.context_window,
             body.max_output_tokens or None, body.concurrency,
             body.effort_param.strip(), body.effort_value.strip(), int(body.vision), body.api_protocol,
             body.cache_strategy, body.first_token_timeout_s, body.idle_timeout_s, int(body.enabled),
             body.price_input, body.price_output, body.price_cache, mid),
        )
        prices.sync(db, mid)  # a changed price (or name) counts from today (ADR 0105)
        # A raised concurrency limit must wake calls waiting for a slot.
        state.scheduler.notify(mid)
        return {"ok": True}

    @api.delete("/models/{mid}")
    def delete_model(mid: int):
        db.execute("DELETE FROM models WHERE id = ?", (mid,))
        return {"ok": True}

    @api.post("/models/{mid}/reset-cooldown")
    def reset_cooldown(mid: int):
        state.scheduler.clear_cooldown(mid)
        return {"ok": True}

    @api.post("/models/{mid}/test")
    async def test_model(mid: int):
        """One real call that also checks whether the model can call tools."""
        model = db.get_model(mid)
        if not model:
            raise HTTPException(404, "model not found")
        ping = {
            "type": "function",
            "function": {
                "name": "ping", "description": "Reply to a ping.",
                "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            },
        }
        started = time.monotonic()
        first_to, idle_to = llm.model_timeouts(model, db.all_settings())
        try:
            resp = await llm.chat(
                model, [{"role": "user", "content": "Call the ping tool with text \"ok\"."}], [ping],
                idle_timeout=idle_to,
                first_token_timeout=first_to,
            )
        except llm.LLMError as e:
            return {"ok": False, "error": str(e), "latency_ms": int((time.monotonic() - started) * 1000)}
        msg = resp["message"]
        return {
            "ok": True, "tool_calling": bool(msg.get("tool_calls")), "content": msg.get("content") or "",
            "latency_ms": int((time.monotonic() - started) * 1000),
        }

    # -- 模型导入（ADR 0072） ------------------------------------------------------
    # 两个接口都是 POST，都要写令牌：扫描会读主目录里的密钥并拿它们发请求，服务监听非本机地址时
    # 读接口不校验令牌，不能让谁都能触发。扫描结果在内存里保留一段时间，导入按扫描结果点名模型。
    import_scans: dict[str, modelimport.ScanResult] = {}  # 扫描 id -> 扫描结果

    @api.post("/import/models/scan")
    async def scan_model_import():
        """发现外部 agent 并探测供应商，返回打码后的结果和扫描 id；顺手清掉过期的扫描。"""
        result = await modelimport.scan(db)
        now = time.time()
        for sid in [k for k, v in import_scans.items() if now - v.created > IMPORT_SCAN_TTL_S]:
            del import_scans[sid]
        import_scans[result.id] = result
        return modelimport.view(result, mask=mask)

    @api.post("/import/models")
    def run_model_import(body: ModelImportIn):
        """按扫描结果导入勾选的模型；扫描过期返回 409，点名不存在返回 400。"""
        result = import_scans.get(body.scan_id)
        if result is None or time.time() - result.created > IMPORT_SCAN_TTL_S:
            raise HTTPException(409, "the scan has expired, scan again")
        try:
            return modelimport.apply(db, result, body.agent, body.picks, include_failed=body.include_failed)
        except modelimport.ImportInputError as e:
            raise HTTPException(400, str(e))

    # -- settings, system prompt, tool descriptions ----------------------------
    @api.get("/settings")
    def get_settings():
        out = {k: db.get_setting(k) for k in DEFAULT_SETTINGS}
        # The system-MCP default has no built-in value of its own: an install
        # that never saved the split setting is shown the shared MCP default
        # it has been following, so the checkbox does not lie about what new
        # conversations get.
        out["default_session_system_mcp"] = db.get_setting(
            "default_session_system_mcp", db.get_setting("default_session_mcp"))
        for key in SECRET_SETTINGS:
            out[key] = mask(out[key])
        out["system_prompt"] = db.get_setting("system_prompt") or DEFAULT_SYSTEM_PROMPT
        out["mode_prompts"] = {m: db.get_setting(f"mode_prompt_{m}") or text for m, text in DEFAULT_MODE_PROMPTS.items()}
        out["tool_descriptions"] = tool_descriptions(db)
        out["defaults"] = {
            **{k: v for k, v in DEFAULT_SETTINGS.items() if k not in SECRET_SETTINGS},
            "system_prompt": DEFAULT_SYSTEM_PROMPT,
            "mode_prompts": DEFAULT_MODE_PROMPTS,
            "tool_descriptions": DEFAULT_TOOL_DESCRIPTIONS,
        }
        return out

    @api.put("/settings")
    async def put_settings(body: SettingsIn):
        data = body.model_dump(exclude_none=True)
        if "currency" in data:
            if data["currency"] not in prices.CURRENCIES:
                raise HTTPException(400, f"currency must be one of {', '.join(prices.CURRENCIES)}")
            db.set_setting("currency", data["currency"])
        for key in ("command_timeout_s", "command_timeout_max_s"):
            if key in data:
                if data[key] < 1:
                    raise HTTPException(400, f"{key} must be at least 1")
                db.set_setting(key, data[key])
        for key in ("max_steps_task", "max_steps_chat", "chat_timeout_s"):  # 0 = no limit
            if key in data:
                if data[key] < 0:
                    raise HTTPException(400, f"{key} must be 0 or greater")
                db.set_setting(key, data[key])
        if "pinned_model_retries" in data:
            value = int(data["pinned_model_retries"])
            if not 0 <= value <= 20:
                raise HTTPException(400, "pinned_model_retries must be between 0 and 20")
            db.set_setting("pinned_model_retries", value)
        if "auto_model_retries" in data:
            value = int(data["auto_model_retries"])
            if not 1 <= value <= 10:
                raise HTTPException(400, "auto_model_retries must be between 1 and 10")
            db.set_setting("auto_model_retries", value)
        if "auto_failover_models" in data:
            value = int(data["auto_failover_models"])
            if not 1 <= value <= 99:
                raise HTTPException(400, "auto_failover_models must be between 1 and 99")
            db.set_setting("auto_failover_models", value)
        for key in ("max_concurrency", "task_timeout_s", "idle_timeout_s", "first_token_timeout_s", "cooldown_s"):
            if key in data:
                if data[key] <= 0:
                    raise HTTPException(400, f"{key} must be greater than 0")
                db.set_setting(key, data[key])
        if "retention_days" in data:  # the data retention (ADR 0106)
            value = float(data["retention_days"])
            if not RETENTION_MIN <= value <= RETENTION_MAX:
                raise HTTPException(400, f"retention_days must be between {RETENTION_MIN} and {RETENTION_MAX}")
            db.set_setting("retention_days", value)
        if "archive_retention_days" in data:
            value = float(data["archive_retention_days"])
            if not ARCHIVE_RETENTION_MIN <= value <= ARCHIVE_RETENTION_MAX:
                raise HTTPException(400, f"archive_retention_days must be between "
                                         f"{ARCHIVE_RETENTION_MIN} and {ARCHIVE_RETENTION_MAX}")
            db.set_setting("archive_retention_days", value)
        if "compaction_threshold_chat" in data:
            _check_threshold("compaction_threshold_chat", data["compaction_threshold_chat"])
            db.set_setting("compaction_threshold_chat", float(data["compaction_threshold_chat"]))
        if "soft_trim_threshold" in data:
            val = float(data["soft_trim_threshold"])
            if val != 0 and not (COMPACTION_THRESHOLD_MIN <= val <= 0.9):
                raise HTTPException(400, f"soft_trim_threshold must be 0 or between {COMPACTION_THRESHOLD_MIN} and 0.9")
            db.set_setting("soft_trim_threshold", val)
        if "compaction_cache_reuse" in data:
            db.set_setting("compaction_cache_reuse", bool(data["compaction_cache_reuse"]))
        if "summary_model_id" in data:
            mid = int(data["summary_model_id"])
            if mid < 0 or (mid > 0 and db.get_model(mid) is None):
                raise HTTPException(400, "summary_model_id must be 0 or an existing model id")
            db.set_setting("summary_model_id", mid)
        if "mcp_defer_threshold" in data:
            val = int(data["mcp_defer_threshold"])
            if val < 0:
                raise HTTPException(400, "mcp_defer_threshold must be 0 or greater")
            db.set_setting("mcp_defer_threshold", val)
        if "probe_programs" in data:
            value = (data["probe_programs"] or "").strip()
            if value != str(db.get_setting("probe_programs") or ""):
                db.set_setting("probe_programs", value)
                await state.probe_runtime()  # a changed list is probed again at once
        for key in ("mcp_enabled", "default_session_mcp", "default_session_system_mcp",
                    "default_session_skills", "default_session_system", "default_session_schedules",
                    "default_session_tasks", "default_session_bash_bg", "default_session_modify_exec",
                    "default_session_project_instructions", "default_session_system_instructions",
                    "task_bash_background", "task_modify_exec",
                    "task_system_mcp", "task_system_skills", "task_system_instructions",
                    "default_session_vision", "default_session_image_gen", "default_session_video_gen",
                    "task_vision", "task_generate_image", "task_generate_video", "default_session_memory", "task_memory"):
            if key in data:
                db.set_setting(key, bool(data[key]))
        for key in ("model_sort_chat", "model_sort_task"):
            if key in data:
                fallback = "high" if key == "model_sort_chat" else "speed"
                value = str(data[key] or fallback)
                # "random" is an order for tasks only (ADR 0033): a conversation
                # draws once at creation and pins, it never follows it per turn.
                allowed = Scheduler.SORT_ORDERS if key == "model_sort_chat" else Scheduler.TASK_ORDERS
                if value not in allowed:
                    raise HTTPException(400, f"{key} must be one of: {', '.join(allowed)}")
                db.set_setting(key, value)
        if "default_chat_choice" in data:
            value = str(data["default_chat_choice"] or "high")
            if value not in ("last", "random") and value not in Scheduler.SORT_ORDERS:
                raise HTTPException(400, "default_chat_choice must be 'last', 'random' or one of: "
                                    + ", ".join(Scheduler.SORT_ORDERS))
            db.set_setting("default_chat_choice", value)
            # One setting drives the dialog and the runtime: an auto order is
            # mirrored into model_sort_chat (the chat turn / scheduler order);
            # "last" and "random" (both pin at creation) keep whatever order
            # is saved, so sessions that follow the system are left alone.
            if value in Scheduler.SORT_ORDERS:
                db.set_setting("model_sort_chat", value)
        for key in SECRET_SETTINGS:
            if key in data:
                db.set_setting(key, keep_or_replace(data[key], db.get_setting(key)))
        _put_integration_settings(data)
        if "system_prompt" in data:
            text = data["system_prompt"]
            if not text.strip() or text == DEFAULT_SYSTEM_PROMPT:
                db.delete_setting("system_prompt")  # back to the built-in default
            else:
                db.set_setting("system_prompt", text)
        for mode, text in (data.get("mode_prompts") or {}).items():
            if mode not in DEFAULT_MODE_PROMPTS:
                continue
            if not text.strip() or text == DEFAULT_MODE_PROMPTS[mode]:
                db.delete_setting(f"mode_prompt_{mode}")
            else:
                db.set_setting(f"mode_prompt_{mode}", text)
        if "tool_descriptions" in data:
            custom = {
                name: text for name, text in data["tool_descriptions"].items()
                if name in DEFAULT_TOOL_DESCRIPTIONS and text.strip() and text != DEFAULT_TOOL_DESCRIPTIONS[name]
            }
            changed = custom != (db.get_setting(DESCRIPTIONS_KEY) or {})
            db.set_setting(DESCRIPTIONS_KEY, custom)
            if changed:
                await state.mcp.notify_tools_changed()
        # The saved prompt-affecting settings reach the sessions' stored
        # snapshots by the snapshot rules (ADR 0110): a task switch is a prompt
        # change those sessions take at once. A template or section edit waits
        # for the sessions' next natural invalidation — the day rollover — so a
        # warm cache is not broken the moment it is saved; new sessions take it
        # at once either way.
        if any(k in data for k in ("task_bash_background", "task_modify_exec", "task_system_mcp",
                                   "task_system_skills", "task_system_instructions", "task_vision",
                                   "task_generate_image", "task_generate_video", "task_memory")):
            db.mark_task_prompt_snapshots_stale()
        state.tasks._pump()  # a higher concurrency limit takes effect at once
        return {"ok": True}

    def _put_integration_settings(data: dict) -> None:
        """The integration settings (ADR 0057): checked, saved, then written
        onto every integration session so its next turn runs under them."""
        keys = [k for k in data if k.startswith("integration_")]
        if not keys:
            return
        # "random" draws afresh every turn of an integration session (ADR 0033)
        if "integration_model_sort" in data and data["integration_model_sort"] not in Scheduler.TASK_ORDERS:
            raise HTTPException(400, f"integration_model_sort must be one of: {', '.join(Scheduler.TASK_ORDERS)}")
        if "integration_model_id" in data:
            value = int(data["integration_model_id"] or 0)
            if value < 0 or (value > 0 and db.get_model(value) is None):
                raise HTTPException(400, "integration_model_id must be 0 (automatic) or an existing model")
        for key in ("integration_max_steps", "integration_timeout_s"):
            if key in data and data[key] < 0:
                raise HTTPException(400, f"{key} must be 0 or greater")
        if "integration_compaction_threshold" in data:
            _check_threshold("integration_compaction_threshold", data["integration_compaction_threshold"])
        if "integration_switches" in data:
            unknown = set(data["integration_switches"]) - set(integrations.SWITCH_KEYS)
            if unknown:
                raise HTTPException(400, f"unknown integration switches: {', '.join(sorted(unknown))}")
        if "integration_enabled" in data:
            db.set_setting("integration_enabled", bool(data["integration_enabled"]))
        if "integration_model_sort" in data:
            db.set_setting("integration_model_sort", data["integration_model_sort"])
        if "integration_model_id" in data:
            db.set_setting("integration_model_id", int(data["integration_model_id"] or 0))
        for key in ("integration_max_steps", "integration_timeout_s"):
            if key in data:
                db.set_setting(key, int(data[key]))
        if "integration_compaction_threshold" in data:
            db.set_setting("integration_compaction_threshold", float(data["integration_compaction_threshold"]))
        if "integration_switches" in data:
            saved = integrations.switches(db)
            saved.update({k: bool(v) for k, v in data["integration_switches"].items()})
            db.set_setting("integration_switches", saved)
        state.integrations.sync_sessions()

    # -- access tokens ---------------------------------------------------------
    @api.post("/auth/check")
    def auth_check(request: Request):
        """Tells the panel whether the token it holds is valid (the middleware
        has already answered 401 if it is not) and what it may do: manage the
        tokens, use the terminal (ADR 0061)."""
        row = db.find_token(extract_token(request.headers)) or {}
        return {"ok": True, "admin": bool(row.get("admin")), "terminal": bool(row.get("terminal"))}

    def _token_out(t: dict) -> dict:
        out = {"id": t["id"], "name": t["name"], "prefix": t["prefix"],
               "created_at": t["created_at"], "last_used_at": t["last_used_at"],
               "external": bool(t.get("external")), "admin": bool(t.get("admin")),
               "terminal": bool(t.get("terminal")), "webhook": bool(t.get("webhook"))}
        if t.get("token"):
            out["token"] = t["token"]  # stored in plain text, so the panel can copy it again
        return out

    def _admin(request: Request) -> dict:
        """Only an administrator token manages the tokens, the list included
        (ADR 0061, replacing the open list of ADR 0012)."""
        row = db.find_token(extract_token(request.headers))
        if row is None:
            raise HTTPException(401, "missing or invalid access token", headers={"WWW-Authenticate": "Bearer"})
        if not row.get("admin"):
            raise HTTPException(403, "only an administrator token may manage the access tokens")
        return row

    @api.get("/tokens")
    def list_tokens(request: Request):
        _admin(request)
        return [_token_out(t) for t in db.list_tokens()]

    @api.post("/tokens")
    def create_token(request: Request, body: TokenIn):
        """The server generates the value; it is returned this once and cannot be retrieved later."""
        _admin(request)
        out = db.create_token(body.name, external=body.external, admin=body.admin, terminal=body.terminal,
                              webhook=body.webhook)
        return {**_token_out(out), "token": out["token"]}

    # Async: taking the terminal away drops that token's terminal connections,
    # which live on the event loop.
    @api.put("/tokens/{tid}")
    async def update_token(request: Request, tid: int, body: TokenUpdateIn):
        """Tick or untick the token's permissions: administrator, external API
        (ADR 0057), terminal (ADR 0062)."""
        _admin(request)
        try:
            row = db.update_token(tid, external=body.external, admin=body.admin, terminal=body.terminal,
                                  webhook=body.webhook)
        except LastAdminError as e:
            raise HTTPException(400, str(e)) from None
        if row is None:
            raise HTTPException(404, "token not found")
        if not row["terminal"]:
            state.terminal.revoke(tid)
        return {"ok": True, "token": _token_out(row)}

    @api.delete("/tokens/{tid}")
    async def delete_token(request: Request, tid: int):
        _admin(request)
        try:
            deleted = db.delete_token(tid)
        except LastAdminError as e:
            raise HTTPException(400, str(e)) from None
        if not deleted:
            raise HTTPException(404, "token not found")
        state.terminal.revoke(tid)
        return {"ok": True}

    # -- web terminal (ADR 0062) ---------------------------------------------------
    @api.websocket("/terminal")
    async def terminal_socket(ws: WebSocket):
        # Browsers do not hold WebSockets to the same-origin rule, and the HTTP
        # middleware above does not see them: check the page's origin here.
        origin = ws.headers.get("origin")
        if origin and not allowed_origin(origin, ws.headers.get("host", "")):
            await ws.close(code=terminal.CLOSE_FORBIDDEN)
            return
        await ws.accept()
        # A browser WebSocket cannot carry headers, so the token comes in the first message.
        try:
            first = json.loads(await asyncio.wait_for(ws.receive_text(), terminal.AUTH_TIMEOUT_S))
        except (asyncio.TimeoutError, ValueError, KeyError, RuntimeError, WebSocketDisconnect):
            first = None
        if not isinstance(first, dict) or first.get("type") != "auth":
            await ws.close(code=terminal.CLOSE_BAD_REQUEST)
            return
        row = db.find_token(str(first.get("token") or ""))
        if row is None:
            await ws.close(code=terminal.CLOSE_UNAUTHORIZED)
            return
        if not row.get("terminal"):
            await ws.close(code=terminal.CLOSE_FORBIDDEN)
            return
        db.touch_token(row["id"])

        def allowed() -> bool:
            # every message re-checks: the token may have lost the terminal or be gone,
            # also through `mrouteagent token --reset` from another process
            now = db.one("SELECT terminal FROM tokens WHERE id = ?", (row["id"],))
            return bool(now and now["terminal"])

        await state.terminal.serve(ws, row["id"], first, allowed)

    # -- integrations (ADR 0057) --------------------------------------------------
    def _integrations_on() -> None:
        if not integrations.enabled(db):
            raise HTTPException(404, "integrations are off: switch them on in the integration settings")

    def _external(request: Request) -> None:
        """The integration API wants the switch on and a token ticked for it."""
        _integrations_on()
        row = db.find_token(extract_token(request.headers))
        if row is None:
            raise HTTPException(401, "missing or invalid access token", headers={"WWW-Authenticate": "Bearer"})
        if not row.get("external"):
            raise HTTPException(403, "this access token may not use the integration API: tick "
                                     "\"external API\" for it under the access tokens")
        db.touch_token(row["id"])

    def _integration(fn, *args):
        try:
            return fn(*args)
        except integrations.IntegrationError as e:
            raise HTTPException(e.status, str(e)) from None

    # Handlers that queue or cancel turns are `async def`: they run on the
    # event loop, where the task manager lives.
    @api.post("/integrations/messages")
    async def integration_message(request: Request, body: dict[str, Any]):
        _external(request)
        return _integration(state.integrations.receive, body)

    @api.post("/integrations/new")
    async def integration_new(request: Request, body: dict[str, Any]):
        _external(request)
        return _integration(state.integrations.new, body)

    @api.post("/integrations/stop")
    async def integration_stop(request: Request, body: dict[str, Any]):
        _external(request)
        return _integration(state.integrations.stop, body)

    @api.post("/integrations/compact")
    async def integration_compact(request: Request, body: dict[str, Any]):
        _external(request)
        return _integration(state.integrations.compact, body)

    @api.get("/integrations/status")
    async def integration_status(request: Request, source: str = "", conversation: str = ""):
        _external(request)
        return _integration(state.integrations.status, source, conversation)

    @api.get("/integrations/events")
    async def integration_events(request: Request, source: str = "", after: int = 0):
        """The events of one source's integration sessions, from the one after
        `after` (or the Last-Event-ID header) on, then as they happen. A
        negative `after` means from now on: nothing kept is replayed. The
        stream opens with a `ready` event telling where it starts."""
        _external(request)
        if not integrations.SOURCE_RE.match(source):
            raise HTTPException(400, "source must be 1-32 characters of a-z, 0-9, '_' or '-'")
        last_seen = (request.headers.get("last-event-id") or "").strip()
        if last_seen.isdigit():
            after = max(after, int(last_seen))
        hub = state.integrations

        async def gen():
            # Watched before the first read: an event recorded meanwhile sets
            # the flag, and the next read picks it up from the database.
            flag = hub.watch(source)
            last = hub.latest_event_id() if after < 0 else after
            try:
                yield f"event: ready\ndata: {json.dumps({'type': 'ready', 'after': last})}\n\n"
                while True:
                    flag.clear()
                    while True:
                        rows = hub.events_after(source, last)
                        for ev in rows:
                            last = ev["id"]
                            yield f"id: {ev['id']}\nevent: {ev['type']}\ndata: {json.dumps(ev, ensure_ascii=False)}\n\n"
                        if len(rows) < 500:
                            break
                    if not integrations.enabled(db):
                        return  # switched off: the stream ends, reconnecting gets 404
                    try:
                        await asyncio.wait_for(flag.wait(), 15)
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"
            finally:
                hub.unwatch(source, flag)

        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @api.get("/integrations/prompt-preview")
    def integration_prompt_preview():
        """The prompt a turn of an integration session would get under the
        integration settings of right now (ADR 0058), with what each message
        decides left as variables, like the AgentTask preview (ADR 0033)."""
        _integrations_on()
        out = state.agent.preview_integration(integrations.session_fields(db)["options"])
        out["user_message"] = integrations.shown_message("{source_name}", "{conversation_name}", "{sender}", "{text}")
        out["variables"] += ["{source_name}", "{conversation_name}", "{sender}", "{text}"]
        out["cwd"] = str(integrations.root(db))
        return out

    # 面板详情弹窗的两个写操作（ADR 0095）：任何有效面板写令牌都能调用（中间件已校验），
    # 不要求「外部 API 接入」勾选，所以不用 _external()；接入总开关仍然检查。
    def _panel_integration_session(session_id: str) -> dict:
        session = db.get_session(session_id)
        if session is None or not session["ext_source"]:
            raise HTTPException(404, "integration session not found")
        return session

    @api.post("/integrations/sessions/{session_id}/stop")
    async def integration_panel_stop(request: Request, session_id: str):
        _integrations_on()
        _panel_integration_session(session_id)
        row = db.find_token(extract_token(request.headers)) or {}
        return _integration(state.integrations.panel_cancel, session_id, "stop", str(row.get("name") or ""))

    @api.post("/integrations/sessions/{session_id}/cancel-queued")
    async def integration_panel_cancel_queued(request: Request, session_id: str):
        _integrations_on()
        _panel_integration_session(session_id)
        row = db.find_token(extract_token(request.headers)) or {}
        return _integration(state.integrations.panel_cancel, session_id, "queued", str(row.get("name") or ""))

    @api.get("/integrations/sessions")
    def integration_sessions(limit: int = 50, offset: int = 0):
        """The integration page's list: an open read like the other panel lists."""
        _integrations_on()
        return state.integrations.list_sessions(limit, offset)

    # -- assistant (ADR 0073) -----------------------------------------------------
    def _assistant_on() -> None:
        if not assistant.enabled(db):
            raise HTTPException(404, "the sentinel is off: switch it on in the sentinel settings")

    def _assistant(fn, *args):
        try:
            return fn(*args)
        except assistant.AssistantError as e:
            raise HTTPException(e.status, str(e)) from None

    @api.get("/assistant")
    def get_assistant():
        """The assistant's settings and runtime state. Readable while off: the
        settings page needs the switches to turn it on."""
        return state.assistant.view()

    @api.put("/assistant")
    def put_assistant(body: dict[str, Any]):
        _assistant(state.assistant.apply_settings, body)
        # Off means the sentinel does not exist: nothing queued or held survives.
        if not assistant.enabled(db):
            state.assistant.discard_all()
        return state.assistant.view()

    @api.post("/assistant/stop")
    def assistant_stop():
        _assistant_on()
        return {"cancelled": state.assistant.stop_current()}

    @api.get("/assistant/queue")
    def assistant_queue():
        """The pending queue's contents (ADR 0078): what the assistant tab's
        queue badge counts, listed oldest first for its queue dialog."""
        _assistant_on()
        return {"items": state.assistant.queue_items()}

    @api.delete("/assistant/queue/{item_id}")
    def assistant_queue_cancel(item_id: int):
        """Remove one pending event by id — the queue dialog's cancel button
        (ADR 0079). removed=False when the queue moved on meanwhile."""
        _assistant_on()
        return {"removed": state.assistant.cancel_queued(item_id)}

    @api.get("/assistant/prompt-preview")
    def assistant_prompt_preview(trigger: str = "input"):
        """What a turn of the assistant session would be given under the
        settings of right now (ADR 0083): the trigger's mode paragraph is part
        of the system prompt (ADR 0073), so the preview shows it where it
        lands. Readable while off: the settings page assembles the prompts
        before the switch goes on, and the preview only assembles text. The
        user message is a sample per trigger — only the trigger content ever
        reaches the model as a message (ADR 0073)."""
        if trigger not in ("heartbeat", "input"):
            raise HTTPException(400, "trigger must be heartbeat or input")
        out = state.agent.preview_assistant(trigger)
        if trigger == "heartbeat":
            # one turn per enabled inspection content, in list order (ADR 0104)
            out["user_blocks"] = [{"text": item["text"]} for item in assistant.inspection_items(db) if item["enabled"]]
        else:
            # one sample per input (ADR 0104): a page message, a turn of webhook instructions, a turn of events
            sample = {"text": "{text}", "source_name": "{source_name}", "priority": "{priority}", "extra": None}
            out["user_blocks"] = [{"text": "（输入任务来源：值守页面）\n\n{text}"}] + [
                {"text": assistant.webhook_turn(kind, [{"id": 1, "priority": 0,
                                                        "block": assistant.webhook_block(kind, sample)}])}
                for kind in assistant.WEBHOOK_INPUTS]
            out["variables"] += ["{text}", "{source_name}", "{priority}"]
        out["cwd"] = str(assistant.root(db))
        return out

    @api.post("/assistant/session")
    def assistant_session():
        """Create the resident conversation now, so the settings page's
        session-level switches and the assistant tab have it to work with."""
        _assistant_on()
        sid = _assistant(state.assistant.ensure_session)
        session = db.get_session(sid)
        return {"session_id": sid, "cwd": session["cwd"]}

    @api.post("/assistant/message")
    async def assistant_message(body: MessageIn):
        """A message typed in the assistant tab joins the pending queue and is
        handled in order when the window opens (or on the next assistant tick)."""
        _assistant_on()
        text = (body.text or "").strip()
        if not text:
            raise HTTPException(400, "the message is empty")
        return state.assistant.receive_panel_message(text)

    def _webhook_token(request: Request) -> None:
        """The webhook is the assistant's trust boundary (ADR 0073): the token
        must be ticked for it, and the master switch must be on."""
        row = db.find_token(extract_token(request.headers))
        if row is None:
            raise HTTPException(401, "missing or invalid access token", headers={"WWW-Authenticate": "Bearer"})
        if not row.get("webhook"):
            raise HTTPException(403, "this access token may not use the assistant webhook: tick "
                                     "\"webhook\" for it under the access tokens")
        if not assistant.enabled(db):
            raise HTTPException(404, "sentinel is off: switch it on in the sentinel settings")
        db.touch_token(row["id"])

    @api.post("/assistants/webhook")
    async def assistant_webhook(request: Request, body: dict[str, Any]):
        """The outside world's way in, for instructions: what the sentinel is
        asked to do (ADR 0073, 0104). Strictly separate from the integration
        messages: a DingTalk message never wakes the sentinel, a webhook
        request never lands in an integration session."""
        _webhook_token(request)
        return _assistant(state.assistant.receive_webhook, body)

    @api.post("/assistants/events")
    async def assistant_events(request: Request, body: dict[str, Any]):
        """The way in for events: what happened, reported to the sentinel
        (ADR 0104). They wait in the pending queue and go to the model
        together, as one turn; there is no receipt."""
        _webhook_token(request)
        return _assistant(state.assistant.receive_event, body)

    @api.get("/assistants/webhook/tasks/{task_id}")
    def assistant_webhook_task(request: Request, task_id: str):
        """The pusher pulls its turn's status and result — the service never
        calls out. Only turns of the assistant session, only while on."""
        _webhook_token(request)
        task = db.get_task(task_id)
        session = db.get_session(task["session_id"]) if task and task["session_id"] else None
        if task is None or session is None or (session["caller"] or "") != ASSISTANT_CALLER:
            raise HTTPException(404, "no such sentinel turn")
        return {"task_id": task["id"], "status": task["status"], "result": task["result"],
                "error": task["error"], "created_at": task["created_at"], "finished_at": task["finished_at"]}

    # -- downstream MCP servers ------------------------------------------------
    @api.get("/downstream")
    def list_downstream():
        live = {c["id"]: c for c in state.downstream.status()}
        out = []
        for row in db.all("SELECT * FROM downstream ORDER BY id"):
            c = live.get(row["id"], {})
            cfg = json.loads(row["config"])
            if cfg.get("headers"):
                cfg["headers"] = {k: mask(v) for k, v in cfg["headers"].items()}
            if cfg.get("env"):
                cfg["env"] = {k: mask(v) for k, v in cfg["env"].items()}
            out.append({
                "id": row["id"], "name": row["name"], "enabled": bool(row["enabled"]), "config": cfg,
                "state": c.get("state", "disabled"), "error": c.get("error", ""), "tools": c.get("tools", []),
                "info": c.get("info", {}), "instructions": c.get("instructions", ""),
            })
        return out

    @api.post("/downstream/import")
    async def import_downstream(body: DownstreamImport):
        try:
            servers = parse_mcp_servers(body.json_text)
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        ids = []
        for name, cfg in servers.items():
            db.execute(
                "INSERT INTO downstream(name, config) VALUES(?, ?) "
                "ON CONFLICT(name) DO UPDATE SET config = excluded.config",
                (name, json.dumps(cfg, ensure_ascii=False)),
            )
            ids.append(db.one("SELECT id FROM downstream WHERE name = ?", (name,))["id"])
        for i in ids:
            await state.downstream.reload(i)
        return {"imported": list(servers)}

    @api.put("/downstream/{did}")
    async def update_downstream(did: int, body: DownstreamIn):
        """Edit one server: rename it and replace its config. The list shows the
        values of env and headers masked; a masked value that comes back keeps
        what is stored under that key, so a secret need not be typed again."""
        old = db.one("SELECT * FROM downstream WHERE id = ?", (did,))
        if not old:
            raise HTTPException(404, "server not found")
        name = body.name.strip()
        if not name:
            raise HTTPException(400, "a server needs a name")
        try:
            cfg = parse_mcp_servers({name: body.config})[name]
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        stored = json.loads(old["config"])
        for field in ("env", "headers"):
            if field in cfg:
                before = stored.get(field) or {}
                cfg[field] = {k: keep_or_replace(v, before.get(k, "")) if isinstance(v, str) else v
                              for k, v in cfg[field].items()}
        if db.one("SELECT id FROM downstream WHERE name = ? AND id != ?", (name, did)):
            raise HTTPException(409, f"a server named {name!r} already exists")
        db.execute("UPDATE downstream SET name = ?, config = ? WHERE id = ?",
                   (name, json.dumps(cfg, ensure_ascii=False), did))
        await state.downstream.reload(did)
        return {"ok": True}

    @api.put("/downstream/{did}/enabled")
    async def enable_downstream(did: int, body: EnabledIn):
        db.execute("UPDATE downstream SET enabled = ? WHERE id = ?", (int(body.enabled), did))
        await state.downstream.reload(did)
        return {"ok": True}

    @api.post("/downstream/{did}/reconnect")
    async def reconnect_downstream(did: int):
        await state.downstream.reload(did)
        return {"ok": True}

    @api.delete("/downstream/{did}")
    async def delete_downstream(did: int):
        db.execute("DELETE FROM downstream WHERE id = ?", (did,))
        await state.downstream.reload(did)
        return {"ok": True}

    # -- system instruction file (ADR 0030) -----------------------------------
    @api.get("/system-instructions")
    def get_system_instructions():
        """The system's own AGENTS.md: the file the system-instructions switch
        injects into every prompt when it is on."""
        path = system_instructions_file()
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return {"path": path, "content": f.read()}
        except OSError:
            return {"path": path, "content": ""}

    @api.put("/system-instructions")
    def put_system_instructions(body: SystemInstructionsIn):
        """Edit the system's own AGENTS.md. The prompt is rebuilt every turn,
        so the next turn picks the change up."""
        path = Path(system_instructions_file())
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body.content, encoding="utf-8")
        except OSError as e:
            raise HTTPException(400, str(e))
        return {"ok": True}

    # -- system skills ---------------------------------------------------------
    @api.get("/system-skills")
    def list_system_skills():
        """Every skill of the system directory, each with whether it is
        switched on globally: a switched-off one is not offered to any
        conversation until it is switched back on here."""
        off = skills.system_off(db)
        return [{**s, "enabled": s["name"] not in off} for s in skills.system_skills()]

    @api.put("/system-skills/{name}/enabled")
    def set_system_skill_enabled(name: str, body: EnabledIn):
        """Switch one system skill on or off for every conversation (the
        setting ``system_skills_off``); the directory and the session switches
        are not touched."""
        if name not in {s["name"] for s in skills.system_skills()}:
            raise HTTPException(404, "skill not found")
        off = skills.system_off(db)
        (off.discard if body.enabled else off.add)(name)
        db.set_setting("system_skills_off", sorted(off))
        return {"ok": True, "enabled": bool(body.enabled)}

    @api.post("/system-skills/import")
    def import_system_skill(body: SystemSkillImportIn):
        try:
            installed = skills.install_system_skill(body.source, body.value.strip())
        except (ValueError, OSError) as e:
            raise HTTPException(400, str(e))
        return {"installed": installed}

    @api.delete("/system-skills/{name}")
    def delete_system_skill(name: str):
        if not skills.delete_system_skill(name):
            raise HTTPException(404, "skill not found")
        return {"ok": True}

    # -- project MCP (read-only view of a session's repository) ---------------
    @api.get("/sessions/{session_id}/project-mcp")
    async def session_project_mcp(session_id: str):
        session = db.get_session(session_id)
        if not session:
            raise HTTPException(404, "session not found")
        if state.project_mcp is not None:
            try:
                await state.project_mcp.ensure(session["cwd"])
            except Exception:
                pass
        return state.project_mcp.status(session["cwd"]) if state.project_mcp else []

    return api
