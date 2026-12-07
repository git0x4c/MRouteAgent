"""Task lifecycle: receipts, queueing, batches with dependencies, concurrency,
time limits, cancellation, restart recovery, retention, and fan-out of trace events
to the panel."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
import traceback
from collections import deque
from typing import Any

from .agent import Agent, OverLimit, TaskFailed, load_settings, over_limit_reason, session_options
from .assistant import ASSISTANT_CALLER
from .defaults import CONCLUSION_PROMPT
from . import skills, project_mcp, scratch
from .tools import bgshell
from .tools.shell import resolve_call_limit_s
from . import activity, runclock
from .db import FINAL_STATUSES, Database, exchange_model
from .integrations import event_keep_days
from .scheduler import USAGE_REFRESH_S
from .schedules import SCHEDULE_CALLER
from .tasktools import TaskTools

log = logging.getLogger(__name__)

RESTART_REASON = "Interrupted by a service restart."

# Bounds of a generated conclusion (ADR 0101, 0103). The captured text is only
# a tail: a model call cancelled mid-stream never produces a complete message.
CONCLUSION_TAIL_CHARS = 4000
CONCLUSION_EVIDENCE_CHARS = 12000
CONCLUSION_TIMELINE_CHARS = 3500
CONCLUSION_GOAL_CHARS = 4000
CONCLUSION_LAST_CONTENT_CHARS = 2000
CONCLUSION_TOOL_ARGS_CHARS = 500
CONCLUSION_TOOL_RESULT_CHARS = 1500
CONCLUSION_MAX_TOOL_CALLS = 8
CONCLUSION_MAX_TOOL_RESULTS = 5
CONCLUSION_MAX_TOKENS = 2000
CONCLUSION_MAX_SWITCHES = 2
CONCLUSION_SECTIONS = ("## 结论", "## 证据", "## 未完成部分")
# The statuses a conclusion can be generated for: ended without a usable
# result. An over-limit turn qualifies only while it has no conclusion (ADR 0103).
CONCLUDABLE_STATUSES = ("cancelled", "failed", "over_limit")
# After its time limit a turn finishes the step in progress and wraps up (ADR
# 0103). It is stopped hard only when it is still going this long after the
# limit plus the longest a command may run.
WRAP_UP_GRACE_S = 120.0

# Modes whose tasks are turns of a conversation: one at a time per session, in
# the order sent. "compact" is a turn that replaces the history by a summary.
TURN_MODES = ("chat", "compact")


def is_exchange(task: dict, status: str) -> bool:
    """一轮以 `status` 结束时算不算一次沟通（ADR 0063）。

    要同时满足：结束状态是完成、超限或已取消（失败不算，ADR 0103）；是对话消息
    （智能体任务、手动压缩不是）；不是定时任务送的（没有人在说话）；本轮
    只用过一个模型（原地重试、轮换回自己仍是一个，换过模型的整轮不算；
    选到模型之前就结束的轮没有模型可记）。"""
    if status not in ("succeeded", "over_limit", "cancelled") or task.get("mode") != "chat":
        return False
    if (task.get("caller") or "") in (SCHEDULE_CALLER, ASSISTANT_CALLER):
        return False  # 定时任务送的、值守心跳与 webhook 唤醒的，都不是人在说话（ADR 0073）
    return exchange_model(task.get("models")) is not None


def _title(text: str) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line[:60]


def prerequisite_results(results: list[tuple]) -> str:
    """What follows the instruction of a task with dependencies once they have
    succeeded: each one's (index in the batch, receipt, result text), and its
    status when it is not `succeeded`. A prerequisite over its limit hands on
    the conclusion it wrote, marked as such (ADR 0103). The prompt preview
    (ADR 0033) shows the same text with variables in it."""
    blocks, partial = [], False
    for index, receipt, result, *rest in results:
        status = rest[0] if rest else "succeeded"
        mark = f' status="{status}"' if status != "succeeded" else ""
        partial = partial or status == "over_limit"
        blocks.append(f'<task index="{index}" id="{receipt}"{mark}>\n{result}\n</task>')
    note = (" A task marked over_limit ran out of its steps or time: its result is a partial conclusion."
            if partial else "")
    return ("\n\n<prerequisite_results>\n"
            f"The tasks this one depends on have finished.{note} Their results:\n\n"
            + "\n\n".join(blocks) + "\n</prerequisite_results>")


class TurnNotInterruptible(Exception):
    """A message cannot cut in: it is not a chat message, or the turn in
    progress is a compaction (ADR 0036)."""


class TaskManager:
    def __init__(self, db: Database, agent: Agent):
        self.db = db
        self.agent = agent
        # The task tools reach the queue through the agent's tool context;
        # attaching here avoids a circular import (tasks builds on agent).
        agent.manager = self
        self.tools = TaskTools(db, self)  # five task tools: for MCP callers and for turns
        self.queue: deque[str] = deque()
        self.running: dict[str, asyncio.Task] = {}
        self._done: dict[str, asyncio.Event] = {}
        self._subs: dict[str, set[asyncio.Queue]] = {}
        self._session_of: dict[str, str] = {}  # task id -> session id, for event fan-out
        self._waiting: dict[str, list[set[str]]] = {}  # turn blocked in `wait` -> the id sets it waits for
        self._children: dict[str, set[str]] = {}  # parent receipt -> its unfinished children
        self._parent_of: dict[str, str] = {}  # child receipt -> parent receipt
        self._dependents: dict[str, set[str]] = {}  # receipt -> held tasks that wait for it
        self._cancelling: set[str] = set()  # running tasks already asked to stop
        self._generating: dict[str, asyncio.Event] = {}  # one conclusion generation per receipt
        self._conclusion_errors: dict[str, str] = {}  # transient failure shown to callers, never stored
        self._stopping = False
        # Called with (receipt, type, data) for every stored trace event, after
        # it is stored and published; the integrations (ADR 0057) listen here.
        self.listeners: list = []
        self._purger: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        activity.set_listener(self.activity_changed)

    # -- lifecycle -----------------------------------------------------------
    async def start(self) -> None:
        # A task that was running when the service went down cannot be resumed
        # safely (half-run commands, half-made edits), so it fails. Queued tasks
        # had not started and simply run now.
        self._loop = asyncio.get_running_loop()
        for row in self.db.all("SELECT id FROM tasks WHERE status = 'running'"):
            self._finish(row["id"], "failed", error=RESTART_REASON)
        for row in self.db.all("SELECT id FROM tasks WHERE status = 'queued' ORDER BY created_at"):
            self._settle(row["id"])  # queues it, unless it still waits for other tasks
        self._purger = asyncio.create_task(self._purge_loop(), name="purge")
        self._pump()

    async def stop(self) -> None:
        self._stopping = True
        if self._purger:
            self._purger.cancel()
        tasks = list(self.running.values())
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)  # let the done-callbacks record the final statuses
        await bgshell.kill_all()  # nothing survives a restart (ADR 0026)

    async def _purge_loop(self) -> None:
        """One integrated pass, every six hours of wall-clock time (ADR 0038):
        everything the data retention covers (ADR 0106) - expired sessions,
        the usage/delivery sweeps, cost data, generation records, integration
        events, orphaned images, the scratchpad's old files - and the audit
        archive by its own retention;
        then the model-selection statistics are added up afresh. The
        deadline is judged on `time.time()` and checked hourly, so the hours a
        suspended machine spends asleep count toward it; the first pass runs
        at startup."""
        next_pass = 0.0
        while True:
            try:
                if time.time() >= next_pass:
                    next_pass = time.time() + USAGE_REFRESH_S
                    days = self.db.retention_days()  # 7 to 365 (ADR 0106)
                    # Use the ids the purge actually removed: the expiry cutoff is
                    # computed once, inside the purge.
                    purged = self.db.purge_older_than_with_ids(days)
                    if purged:
                        log.info("purged %d expired sessions", len(purged))
                    # The archives of the deleted sessions keep their conversation
                    # text for their own retention (ADR 0067).
                    a = self.db.purge_archives_older_than(float(self.db.get_setting("archive_retention_days")))
                    if a:
                        log.info("purged %d expired archives", a)
                    # The full pass over the usage rows: the ones whose task is gone
                    # are dropped. A delivery row always names a task; both go with
                    # the session deletions above, this catches the rest.
                    n = self.db.sweep_model_usage(days)
                    m = self.db.sweep_model_delivery(days)
                    if n or m:
                        log.info("swept %d usage and %d delivery rows of deleted tasks", n, m)
                    # The cost data goes with the usage it belongs to (ADR 0105).
                    c = self.db.sweep_costs()
                    if c:
                        log.info("swept %d cost rows no usage needs", c)
                    # The rest of the stored data follows the same retention (ADR 0106):
                    # generation records go with their session, integration events
                    # are kept 7 days or the retention when shorter.
                    g = self.db.sweep_gen_jobs()
                    e = self.db.purge_integration_events(event_keep_days(self.db))
                    if g or e:
                        log.info("swept %d generation records and %d integration events", g, e)
                    # The scratchpad's files untouched for the retention, walked
                    # off the event loop: it can be a big tree (ADR 0106).
                    f = await asyncio.to_thread(scratch.sweep, self.db.path, days)
                    if f:
                        log.info("swept %d old scratchpad entries", f)
                    # Images no task refers to, untouched for a day (ADR 0053).
                    k = self.agent.store.sweep()
                    if k:
                        log.info("swept %d images no task refers to", k)
                    self.agent.scheduler.refresh_usage()
            except Exception:
                log.exception("purge failed")
            await asyncio.sleep(3600)

    # -- caller-facing operations --------------------------------------------
    def submit(self, instruction: str, cwd: str, caller: str = "", timeout_s: float | None = None,
               source: str = "mcp") -> str:
        """A stand-alone task, from MCP or from the panel: a new session with this one turn.
        `timeout_s` overrides the default time limit for this task only."""
        session_id = self.create_session(cwd, source=source, title=_title(instruction), caller=caller)
        return self._enqueue(session_id, instruction, cwd, caller, "task", timeout_s)

    def new_session_switches(self, cwd: str = "", source: str = "chat") -> dict:
        """The switches a new conversation starts with: the panel's system
        defaults (the chat settings page) and nothing else (ADR 0025). The
        MCP switches belong to each conversation alone and start from the
        system default. A task session carries no switches of its own."""
        if source != "chat":
            return {}
        mcp = bool(self.db.get_setting("default_session_mcp"))
        # The system-MCP switch got its own default later than the shared
        # MCP one: an install that never saved the split setting keeps
        # following `default_session_mcp`, exactly as it did before.
        system_mcp = self.db.get_setting("default_session_system_mcp") \
            if self.db.has_setting("default_session_system_mcp") else mcp
        switches = {
            "project_mcp": mcp,
            "system_mcp": bool(system_mcp),
            "skills": bool(self.db.get_setting("default_session_skills")),
            "system": bool(self.db.get_setting("default_session_system")),
            "schedules": bool(self.db.get_setting("default_session_schedules")),
            "tasks": bool(self.db.get_setting("default_session_tasks")),
            "bash_bg": bool(self.db.get_setting("default_session_bash_bg")),
            "modify_exec": bool(self.db.get_setting("default_session_modify_exec")),
            # The instruction-file switches (ADR 0030): both default on.
            "project_instructions": bool(self.db.get_setting("default_session_project_instructions")),
            "system_instructions": bool(self.db.get_setting("default_session_system_instructions")),
            # The image switch (ADR 0053): off by default.
            "vision": bool(self.db.get_setting("default_session_vision")),
            "image_gen": bool(self.db.get_setting("default_session_image_gen")),
            "video_gen": bool(self.db.get_setting("default_session_video_gen")),
            # The memory switch (ADR 0054): on by default.
            "memory": bool(self.db.get_setting("default_session_memory")),
        }
        # Generation switches are project defaults: a session change is reused
        # by the next conversation in the same working directory.
        project = self.db.get_project(cwd)
        if project:
            try:
                saved = json.loads(project["options"] or "{}")
                for key in ("image_gen", "video_gen"):
                    if isinstance(saved.get(key), bool):
                        switches[key] = saved[key]
            except (TypeError, ValueError):
                pass
        return switches

    def create_session(self, cwd: str, source: str = "chat", title: str = "", caller: str = "",
                       options: str | None = None) -> str:
        """`options` are the session's switches for MCP tools and skills, as a
        stored JSON string; given none, the session starts with
        `new_session_switches` (the system defaults, ADR 0025), and the project's skills
        and MCP config are read once, at creation time, and cached in them.
        A task session stores nothing: an AgentTask follows the task settings
        and never reads the project's skills or MCP config (ADR 0035)."""
        if options is None and source != "chat":
            options = "{}"
        if options is None:
            switches = dict(self.new_session_switches(cwd, source))
            try:
                switches["_skills"] = skills.discover(cwd, system=True, system_off=skills.system_off(self.db))
            except Exception:
                switches["_skills"] = []
            try:
                switches["_project_mcp"] = project_mcp.load(cwd)
            except Exception:
                switches["_project_mcp"] = {}
            options = json.dumps(switches, ensure_ascii=False)
        session_id = "s_" + secrets.token_hex(8)
        self.db.insert_session(session_id, cwd, source, title, caller, options or "{}")
        return session_id

    def send(self, session_id: str, text: str, caller: str = "panel", interrupt: bool = False,
             attachments: list[str] | None = None, on_created=None, meta: dict | None = None) -> str:
        """A message typed in the panel or the TUI: the next turn of an existing
        session. A session runs one turn at a time, so a message sent while a
        turn is still going waits behind it and starts when that turn ends,
        however it ends; until then it can be taken back with `withdraw`.

        With `interrupt` the message does not wait: it cuts in (see
        `interrupt`), in the same step as it is sent, so no other waiting
        message can start in between. While a compaction is the turn in
        progress it waits like any other message (ADR 0036).

        `attachments` are the ids of the images the message carries, already
        checked by the caller (ADR 0053).

        `on_created` is called with the receipt once the turn's row exists and
        before it can start, so a caller can record what belongs with it
        (the integrations do, ADR 0057)."""
        session = self.db.get_session(session_id)
        if session is None:
            raise LookupError("session not found")
        if not session["title"]:
            # Only fill the title if it is still empty: a rename that landed
            # between the read above and here must not be overwritten.
            self.db.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE id = ? AND title = ''",
                            (_title(text), time.time(), session_id))
        receipt = self._enqueue(session_id, text, session["cwd"], caller, "chat", attachments=attachments,
                                on_created=on_created, meta=meta)
        if interrupt:
            try:
                self.interrupt(receipt)
            except TurnNotInterruptible:
                pass  # behind a compaction: it stays in line
        return receipt

    def hold(self, session_id: str, instruction: str, caller: str = "panel",
             timeout_s: float | None = None, meta: dict | None = None) -> str:
        """A turn created now but not started yet (ADR 0073, the debounce): the
        row exists and counts as queued — callers can append to its instruction
        and answer with its receipt — but it is not settled into the queue, so
        it waits for `release`. While an earlier turn of the session is still
        going, the held turn goes ahead naturally when that one ends."""
        session = self.db.get_session(session_id)
        if session is None:
            raise LookupError("session not found")
        receipt = "rcpt_" + secrets.token_hex(8)
        self.db.insert_task(receipt, instruction, session["cwd"], caller, session_id, "chat", timeout_s, meta=meta)
        self._session_of[receipt] = session_id
        self._publish(self.db.add_event(receipt, "status", {"status": "queued"}))
        return receipt

    def release(self, receipt: str) -> None:
        """Let a held turn go ahead (ADR 0073). Nothing happens to a turn that
        already started or ended in the meantime."""
        task = self.db.get_task(receipt)
        if task is None or task["status"] != "queued":
            return
        self._settle(receipt)
        self._pump()

    def compact(self, session_id: str, instructions: str = "", caller: str = "panel", on_created=None) -> str:
        """Compaction asked for by the user: a turn of the session that replaces
        its history by a progress summary. It queues behind a turn in progress
        like a message does, and can be taken back the same way. `instructions`
        is what the summary should pay attention to, and may be empty."""
        session = self.db.get_session(session_id)
        if session is None:
            raise LookupError("session not found")
        return self._enqueue(session_id, instructions, session["cwd"], caller, "compact", on_created=on_created)

    async def delete_session(self, session_id: str) -> None:
        for row in self.db.all("SELECT id FROM tasks WHERE session_id = ? AND status IN ('queued', 'running')", (session_id,)):
            self.cancel(row["id"])
        # Its scheduled tasks go with it: they fired into this conversation only.
        self.db.execute("DELETE FROM schedules WHERE session_id = ?", (session_id,))
        # So do its background shells: nothing can use them any more, and the
        # recycle bin restores records, not processes (ADR 0026).
        await bgshell.kill_session(session_id)
        # To the recycle bin only: the panel can restore the session; nothing
        # here deletes it for good.
        self.db.soft_delete_session(session_id)

    def _enqueue(self, session_id: str, instruction: str, cwd: str, caller: str, mode: str,
                 timeout_s: float | None = None, attachments: list[str] | None = None, on_created=None,
                 meta: dict | None = None) -> str:
        receipt = "rcpt_" + secrets.token_hex(8)
        self.db.insert_task(receipt, instruction, cwd, caller, session_id, mode, timeout_s,
                            attachments=attachments, meta=meta)
        if on_created is not None:
            on_created(receipt)
        self._session_of[receipt] = session_id
        self._publish(self.db.add_event(receipt, "status", {"status": "queued"}))
        self._settle(receipt)  # queues it, unless an earlier turn of the session is still going
        self._pump()
        return receipt

    def is_waiting(self, receipt: str) -> bool:
        """Whether a queued task is held back (behind an earlier turn, or for its dependencies)."""
        task = self.db.get_task(receipt)
        return bool(task) and task["status"] == "queued" and receipt not in self.queue

    def withdraw(self, receipt: str) -> dict | None:
        """Take back a chat message that has not started: it is removed as if
        it had never been sent. Returns the removed task row, or None when
        there is nothing to take back (not a chat turn, already started or
        finished, unknown)."""
        task = self.db.get_task(receipt)
        if task is None or task["mode"] not in TURN_MODES or task["status"] != "queued":
            return None
        try:
            self.queue.remove(receipt)
        except ValueError:
            pass  # it was waiting behind another turn
        # Tell whoever watches before the row goes: afterwards the session of the task is unknown.
        self._publish({"id": None, "task_id": receipt, "ts": time.time(), "type": "status",
                       "data": {"status": "withdrawn"}})
        # Its images lose this reference; a day's grace keeps them for the
        # editor, where the panel puts a taken-back message (ADR 0053).
        self.db.unlink_attachments("SELECT ? AS id", (receipt,))
        self.db.execute("DELETE FROM tasks WHERE id = ?", (receipt,))
        self._session_of.pop(receipt, None)
        event = self._done.pop(receipt, None)
        if event:
            event.set()
        self._settle_next_turn(task["session_id"])
        self._pump()
        return task

    def interrupt(self, receipt: str) -> dict | None:
        """Let a waiting chat message cut in (ADR 0036): it moves ahead of the
        session's other waiting messages, and the turn in progress is stopped
        the way `cancel` stops it, so this message is the next turn. The
        messages it passed stay in line, in their order.

        Returns the task row, or None for an unknown task. Nothing happens to
        a message that has started, or whose turn it is anyway. Raises
        TurnNotInterruptible for anything but a chat message, and while a
        compaction is the turn in progress."""
        task = self.db.get_task(receipt)
        if task is None:
            return None
        if task["mode"] != "chat":
            raise TurnNotInterruptible("only a chat message can cut in")
        if task["status"] != "queued":
            return task  # it started, or ended, in the meantime
        unfinished = self.db.all(
            "SELECT id, mode, status, rowid AS slot, created_at FROM tasks "
            "WHERE session_id = ? AND status IN ('queued', 'running') ORDER BY rowid", (task["session_id"],))
        head = unfinished[0]
        if head["id"] == receipt:
            return task  # nothing is in its way
        if head["mode"] == "compact":
            raise TurnNotInterruptible("a compaction in progress cannot be interrupted")
        # The order of a session's turns is the order of their rows, so cutting
        # in is trading places: this message takes the first place among those
        # that have not started, and the ones it passes move back by one.
        started = head["status"] == "running"
        passed = unfinished[1 if started else 0:]
        passed = passed[:[row["id"] for row in passed].index(receipt) + 1]
        self.db.reorder_tasks([receipt, *(row["id"] for row in passed[:-1])],
                              [(row["slot"], row["created_at"]) for row in passed])
        if started:
            if head["id"] not in self._cancelling:
                self.cancel(head["id"])  # its end lets this message go ahead
        else:
            # The head had not started: it waits for a free runner. This
            # message takes its place there as well.
            self.queue[self.queue.index(head["id"])] = receipt
        self._publish({"id": None, "task_id": receipt, "ts": time.time(), "type": "status",
                       "data": {"status": "queued", "interrupt": True}})
        return self.db.get_task(receipt)

    def _settle_next_turn(self, session_id: str | None) -> None:
        """Let the session's oldest waiting turn go ahead, if nothing is in its way any more."""
        if not session_id:
            return
        nxt = self.db.one("SELECT id FROM tasks WHERE session_id = ? AND status = 'queued' ORDER BY rowid LIMIT 1",
                          (session_id,))
        if nxt:
            self._settle(nxt["id"])

    def execute_batch(self, specs: list[dict], cwd: str, caller: str = "", parent: dict | None = None) -> list[str]:
        """Start a batch of tasks (see tasktools.parse_tasks for a spec). Each
        is a stand-alone task session. Tasks without dependencies are queued
        now and run in parallel up to the concurrency limit; the others are
        held until the tasks they depend on have succeeded. Returns the
        receipts in batch order.

        `parent` is the turn that started the batch, absent for an MCP caller.
        The tasks run in task mode in a delegated session, so they do not get
        the task tools themselves: delegation stops at one level."""
        receipts = ["rcpt_" + secrets.token_hex(8) for _ in specs]
        source = "subtask" if parent else "mcp"
        # Every AgentTask works under the task settings (ADR 0035): the switches
        # of the conversation that started it are not handed down.
        for i, (receipt, spec) in enumerate(zip(receipts, specs)):
            session_id = self.create_session(cwd, source=source, caller=caller,
                                             title=_title(spec["description"] or spec["prompt"]))
            depends_on = [{"index": d, "id": receipts[d]} for d in spec["depends_on"]]
            self.db.insert_task(receipt, spec["prompt"], cwd, caller, session_id, "task",
                                None, depends_on)
            self._session_of[receipt] = session_id
            self._publish(self.db.add_event(receipt, "status", {"status": "queued"}))
            if parent:
                self._children.setdefault(parent["id"], set()).add(receipt)
                self._parent_of[receipt] = parent["id"]
                self.emit(parent["id"], "subtask_spawned", {
                    "child": receipt, "index": i, "description": spec["description"], "session_id": session_id})
        for receipt in receipts:
            self._settle(receipt)
        self._pump()
        if parent:
            activity.changed(self._session(parent["id"]))
        return receipts

    def _settle(self, receipt: str) -> None:
        """Decide what a queued task that is not in the queue yet does next.

        A chat turn is held while an earlier turn of its session is unfinished.
        A task with dependencies is queued when every task it depends on has
        succeeded or ended over its limit with a conclusion (their results are
        appended to its instruction, ADR 0103), skipped when one of them ended
        otherwise, and held otherwise. `_finish` calls this again for
        the held ones."""
        task = self.db.get_task(receipt)
        if task is None or task["status"] != "queued" or receipt in self.queue:
            return
        if task["mode"] in TURN_MODES and self.db.one(
                "SELECT 1 AS x FROM tasks WHERE session_id = ? AND status IN ('queued', 'running') "
                "AND rowid < (SELECT rowid FROM tasks WHERE id = ?) LIMIT 1", (task["session_id"], receipt)):
            return
        deps = json.loads(task.get("depends_on") or "[]")
        results = []
        for dep in deps:
            row = self.db.get_task(dep["id"])
            status = row["status"] if row else "deleted"
            if status == "succeeded" or (status == "over_limit" and row["result"]):
                results.append((dep, row))
            elif row is None or status in FINAL_STATUSES:
                self._finish(receipt, "cancelled",
                             error=f"Skipped: it depends on task [{dep['index']}] ({dep['id']}), which ended as {status}.")
                self._forget_child(receipt)
                return
        if len(results) < len(deps):
            for dep in deps:
                self._dependents.setdefault(dep["id"], set()).add(receipt)
            return
        if deps and "<prerequisite_results>" not in task["instruction"]:
            # A dependent can be settled twice: once when its prerequisites
            # finish, and again when the service restarts while it is still
            # queued. Inject once, or the child sees duplicate results.
            self.db.update_task(receipt, instruction=task["instruction"] + prerequisite_results(
                [(dep["index"], dep["id"], row["result"] or "(no result text)", row["status"])
                 for dep, row in results]))
        self.queue.append(receipt)

    def get(self, receipt: str) -> dict | None:
        task = self.db.get_task(receipt)
        if task and task["status"] == "queued":
            try:
                task["queue_position"] = list(self.queue).index(receipt) + 1
            except ValueError:
                task["queue_position"] = None
        return task

    async def wait_all(self, receipts: list[str], timeout: float, waiter: str | None = None) -> list[dict | None]:
        """Wait until every one of these tasks is final, or for `timeout`
        seconds. `waiter` is the receipt of a turn that blocks on the call:
        while it waits it does not count against the concurrency limit, so the
        tasks it waits for can always start."""
        waited = set(receipts)
        if waiter:
            self._waiting.setdefault(waiter, []).append(waited)
            self._pump()
        try:
            return list(await asyncio.gather(*(self.wait(r, timeout) for r in receipts)))
        finally:
            if waiter:
                waits = self._waiting.get(waiter)
                if waits is not None:
                    if waited in waits:
                        waits.remove(waited)
                    if not waits:
                        del self._waiting[waiter]
                self._pump()

    async def wait(self, receipt: str, timeout: float) -> dict | None:
        task = self.get(receipt)
        if task is None or task["status"] in FINAL_STATUSES:
            return task
        event = self._done.setdefault(receipt, asyncio.Event())
        try:
            await asyncio.wait_for(event.wait(), max(0.0, timeout))
        except asyncio.TimeoutError:
            pass
        return self.get(receipt)

    def cancel(self, receipt: str) -> dict | None:
        task = self.db.get_task(receipt)
        if task is None or task["status"] in FINAL_STATUSES:
            return task
        if receipt in self.running:
            self._cancelling.add(receipt)
            self.running[receipt].cancel()  # _run_one records the final status
            task["status"] = "cancelling"
            return task
        try:
            self.queue.remove(receipt)
        except ValueError:
            pass  # held for its dependencies or behind an earlier turn, so never queued
        self._finish(receipt, "cancelled")
        self._forget_child(receipt)
        self._pump()  # a turn that waited behind this one may have been queued
        return self.db.get_task(receipt)

    @staticmethod
    def _clip(text: Any, limit: int) -> str:
        text = str(text or "")
        return text if len(text) <= limit else text[:limit] + "\n[... clipped ...]"

    @staticmethod
    def _brief_call_arg(name: str, raw_args: Any) -> str:
        text = str(raw_args or "").strip()
        if not text:
            return ""
        try:
            obj = json.loads(text) if isinstance(raw_args, str) else raw_args
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            for key in ("path", "command", "pattern", "query", "url", "urls"):
                val = obj.get(key)
                if val:
                    s = ", ".join(str(x) for x in val[:2]) if isinstance(val, list) else " ".join(str(val).split())
                    return (s[:77] + "...") if len(s) > 80 else s
        flat = " ".join(text.split())
        return (flat[:77] + "...") if len(flat) > 80 else flat

    def _conclusion_snapshot(self, task: dict, events: list[dict]) -> str:
        """Full-timeline bounded material for the conclusion writer:
        - goal & state
        - chronological timeline summary of every earlier round (assistant notes,
          tool actions & pass/fail outcomes) plus modified files list
        - detailed last model call and recent tool results."""
        llm_calls = [e for e in events if e["type"] == "llm_call"]
        last_call = llm_calls[-1] if llm_calls else None
        results_by_id: dict[str, dict] = {}
        all_results: list[dict] = []
        for e in events:
            if e["type"] == "tool_result":
                all_results.append(e)
                data = e.get("data") or {}
                if data.get("id"):
                    results_by_id[str(data["id"])] = data
        results = all_results[-CONCLUSION_MAX_TOOL_RESULTS:]

        begun = float(task.get("started_at") or 0)
        blocks = [
            "<task_goal>", self._clip(task["instruction"], CONCLUSION_GOAL_CHARS), "</task_goal>",
            "<task_state>",
            f"status: {task['status']}",
            f"elapsed seconds: {max(0.0, time.time() - begun):.1f}" if begun else "elapsed seconds: unknown",
            f"rounds: {task.get('rounds') or 0}",
            f"tool_calls: {task.get('tool_calls') or 0}",
        ] + ([f"error: {self._clip(task['error'], CONCLUSION_TAIL_CHARS)}"] if task.get("error") else []) + [
            "</task_state>",
        ]

        modified_files: list[str] = []
        timeline_lines: list[str] = []
        for step_no, ev in enumerate(llm_calls, 1):
            data = ev.get("data") or {}
            text = " ".join(str(data.get("content") or "").split())
            tcs = data.get("tool_calls") or []
            action_parts: list[str] = []
            for tc in tcs[:CONCLUSION_MAX_TOOL_CALLS]:
                fn = tc.get("function") or tc
                name = str(fn.get("name") or tc.get("name") or "?")
                raw_args = fn.get("arguments") or tc.get("arguments") or ""
                cid = str(tc.get("id") or "")
                res = results_by_id.get(cid)
                outcome = ("error" if res.get("is_error") else "ok") if res is not None else "pending"
                brief = self._brief_call_arg(name, raw_args)
                action_parts.append(f"{name}({brief})->{outcome}" if brief else f"{name}->{outcome}")
                if name in ("write", "edit") and outcome == "ok":
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        p = str((parsed or {}).get("path") or "").strip()
                        if p and p not in modified_files:
                            modified_files.append(p)
                    except ValueError:
                        pass
            if ev is last_call:
                continue  # shown in full under <last_model_call>
            line_bits = [f"step {step_no}:"]
            if text:
                line_bits.append(text[:200] + ("..." if len(text) > 200 else ""))
            if action_parts:
                line_bits.append("[" + "; ".join(action_parts) + "]")
            if len(line_bits) > 1:
                timeline_lines.append(" ".join(line_bits))

        if modified_files:
            blocks += ["<modified_files>", "\n".join(modified_files[:40]), "</modified_files>"]
        if timeline_lines:
            timeline = "\n".join(timeline_lines)
            if len(timeline) > CONCLUSION_TIMELINE_CHARS:
                half = CONCLUSION_TIMELINE_CHARS // 2
                timeline = timeline[:half] + "\n[... middle steps omitted ...]\n" + timeline[-half:]
            blocks += ["<timeline_summary>", timeline, "</timeline_summary>"]

        if last_call:
            data = last_call.get("data") or {}
            blocks += ["<last_model_call>",
                       self._clip(data.get("content") or "", CONCLUSION_LAST_CONTENT_CHARS)]
            for call in (data.get("tool_calls") or [])[:CONCLUSION_MAX_TOOL_CALLS]:
                # Stored llm_call events use flat {name, arguments}; accept the
                # nested OpenAI shape as well for hand-made events.
                fn = call.get("function") or call
                name = fn.get("name") or call.get("name") or "?"
                args = fn.get("arguments") or call.get("arguments") or ""
                blocks.append(f"- proposed tool: {name} "
                              f"arguments: {self._clip(args, CONCLUSION_TOOL_ARGS_CHARS)}")
            blocks.append("</last_model_call>")
        for event in results:
            blocks += ["<tool_result>",
                       self._clip((event.get("data") or {}).get("output") or "",
                                  CONCLUSION_TOOL_RESULT_CHARS),
                       "</tool_result>"]
        return self._clip("\n".join(blocks), CONCLUSION_EVIDENCE_CHARS)

    @staticmethod
    def _last_model_label(task: dict, events: list[dict]) -> str:
        """The model of the last completed call, not just the last first-seen
        label in `task.models` (a task switched A→B→A still ends on A)."""
        for event in reversed(events):
            if event["type"] == "llm_call":
                label = (event.get("data") or {}).get("model")
                if label:
                    return str(label)
        labels = json.loads(task.get("models") or "[]")
        return str(labels[-1]) if labels else ""

    async def generate_conclusion(self, receipt: str) -> dict | None:
        """Generate a conclusion for an AgentTask that ended without a usable
        result (cancelled, failed, or over its limit with no conclusion),
        without changing its status or error (ADR 0101, 0103). A conclusion
        that already exists is returned untouched;
        callers arriving during a generation wait for and share it (ADR 0101)."""
        task = self.db.get_task(receipt)
        if task is None or task["status"] not in CONCLUDABLE_STATUSES or task.get("result"):
            return task
        limit = resolve_call_limit_s(load_settings(self.db))
        if receipt in self._generating:
            try:
                await asyncio.wait_for(self._generating[receipt].wait(), limit)
            except asyncio.TimeoutError:
                current = self.db.get_task(receipt) or task
                if not current.get("result"):
                    return {**current, "conclusion_error": "结论仍在生成中，请稍后查询"}
            current = self.db.get_task(receipt) or task
            failure = self._conclusion_errors.get(receipt)
            return {**current, "conclusion_error": failure} if failure else current

        done = asyncio.Event()
        self._generating[receipt] = done
        self._conclusion_errors.pop(receipt, None)

        def failed(message: str) -> dict:
            self._conclusion_errors[receipt] = message
            return {**task, "conclusion_error": message}

        try:
            events = self.db.list_events(receipt)
            snapshot = self._conclusion_snapshot(task, events)
            start_label = self._last_model_label(task, events)
            prompt = (CONCLUSION_PROMPT.format(max_tokens=CONCLUSION_MAX_TOKENS) +
                      "\n<snapshot>\n" + snapshot + "\n</snapshot>\n")
            try:
                written = await asyncio.wait_for(
                    self.agent.one_shot(task, lambda _type, _data: None, prompt,
                                        start_label=start_label,
                                        max_switches=CONCLUSION_MAX_SWITCHES, deadline_s=limit,
                                        max_tokens=CONCLUSION_MAX_TOKENS),
                    limit + 1)
                text = written.strip()
                if not text:
                    return failed("生成结论失败：模型没有给出内容")
                if not all(section in text for section in CONCLUSION_SECTIONS):
                    return failed("生成结论失败：缺少结论、证据、未完成部分三段")
                result = text
            except asyncio.TimeoutError:
                return failed(f"生成结论失败：调用超过 {limit:g} 秒")
            except Exception as e:
                detail = str(e) if isinstance(e, TaskFailed) else f"{type(e).__name__}: {e}"
                return failed(f"生成结论失败：{detail}")
            self.db.update_task(receipt, result=result)
            return self.db.get_task(receipt)
        finally:
            self._generating.pop(receipt, None)
            done.set()

    # -- tasks started by a turn -----------------------------------------------
    def _forget_child(self, receipt: str) -> None:
        """A child that ended without ever running leaves its parent's books here."""
        parent = self._parent_of.pop(receipt, None)
        if parent is not None:
            children = self._children.get(parent)
            if children is not None:
                children.discard(receipt)

    def _cancel_children(self, parent: str) -> None:
        """A turn that ends takes the unfinished tasks it started down with it."""
        children = self._children.pop(parent, None)
        if children:
            for child in children:
                self._parent_of.pop(child, None)
                self.cancel(child)
            activity.changed(self._session(parent))

    # -- execution -----------------------------------------------------------
    def _pump(self) -> None:
        if self._stopping:
            return
        limit = max(1, int(self.db.get_setting("max_concurrency")))
        # A turn blocked in `wait` holds a runner but is idle: not counting it
        # keeps a slot free for the tasks it waits for.
        active = len(self.running) - len(self._waiting.keys() & self.running.keys())
        while self.queue and active < limit:
            receipt = self.queue.popleft()
            # Marked running here, not inside the coroutine, so a task is never
            # seen as "queued" after it has left the queue.
            self.db.update_task(receipt, status="running", started_at=time.time())
            self.emit(receipt, "status", {"status": "running"})
            runner = asyncio.create_task(self._run_one(receipt), name=f"task:{receipt}")
            runner.add_done_callback(lambda _fut, r=receipt: self._on_runner_done(r))
            self.running[receipt] = runner
            active += 1

    def _on_runner_done(self, receipt: str) -> None:
        self.running.pop(receipt, None)
        self._cancelling.discard(receipt)
        self._session_of.pop(receipt, None)
        self._waiting.pop(receipt, None)  # a parent that died while waiting frees its slot again
        # A runner cancelled before its first step never reaches its own
        # handlers, so the final status is settled here.
        task = self.db.get_task(receipt)
        if task and task["status"] not in FINAL_STATUSES:
            if self._stopping:
                self._finish(receipt, "failed", error=RESTART_REASON)
            else:
                self._finish(receipt, "cancelled")
        # A finished child must not hand its slot to a queued task when its
        # parent is about to resume and reclaim its own; the parent's wait_all
        # pumps in that case. If the parent keeps waiting for other tasks, or
        # is not waiting, or is already gone (cancelled, crashed), backfill here.
        parent = self._parent_of.pop(receipt, None)
        if parent is not None:
            children = self._children.get(parent)
            if children is not None:
                children.discard(receipt)
            waits = self._waiting.get(parent)
            if waits and all(self._all_final(w) for w in waits):
                return
        self._cancel_children(receipt)
        self._pump()

    async def _run_one(self, receipt: str) -> None:
        task = self.db.get_task(receipt)
        if task is None:
            return
        limit = self._time_limit(task)
        # The time limit is soft (ADR 0103): once it has passed, the agent lets
        # the step in progress finish and wraps up. The hard stop is a backstop
        # for a step or a wrap-up that does not end; a compaction cannot wrap
        # up, so it is stopped at the limit itself.
        # Both limits count the time the turn ran, not the hours the computer
        # slept in between (runclock).
        grace = 0.0 if task["mode"] == "compact" else self._wrap_up_grace()
        since = runclock.now()
        try:
            result = await runclock.wait_for(
                self.agent.run(task, lambda type_, data: self.emit(receipt, type_, data), time_limit=limit),
                limit + grace if limit > 0 else None,
            )
        except asyncio.TimeoutError:
            if not self.db.one("SELECT 1 AS x FROM events WHERE task_id = ? AND type = 'over_limit' LIMIT 1",
                               (receipt,)):
                # not logged yet: it never reached its wrap-up
                self.agent.log_timeout_delivery(receipt, runclock.now() - since)
            reason = over_limit_reason("time", limit)
            if grace:
                reason += f" It did not wrap up within {grace:g} more seconds, so it was stopped."
            self._finish(receipt, "over_limit", error=reason)
        except OverLimit as e:
            self._finish(receipt, "over_limit", result=e.conclusion or None, error=e.reason)
        except TaskFailed as e:
            # the last model timing out counts as a timed-out wait
            self.agent.log_timeout_delivery(receipt, runclock.now() - since)
            self._finish(receipt, "failed", error=str(e))
        except asyncio.CancelledError:
            pass  # _on_runner_done records cancelled, or interrupted on shutdown
        except Exception as e:
            log.exception("task %s crashed", receipt)
            self._finish(receipt, "failed", error=f"Internal error: {type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")
        else:
            self._finish(receipt, "succeeded", result=result)

    def _wrap_up_grace(self) -> float:
        """How long after its time limit a turn may still run before the hard
        stop: the longest a command may run, plus time for the wrap-up call."""
        try:
            longest = float(self.db.get_setting("command_timeout_max_s") or 0)
        except (TypeError, ValueError):
            longest = 0.0
        return max(0.0, longest) + WRAP_UP_GRACE_S

    def _time_limit(self, task: dict) -> float:
        """Seconds the task may run, 0 for no limit (ADR 0047). A task's own
        `timeout_s` comes first. A chat turn or compaction then follows its
        session's own limit, else the chat setting `chat_timeout_s`; every
        other AgentTask the setting `task_timeout_s`."""
        if task.get("timeout_s"):
            return float(task["timeout_s"])
        if task["mode"] in TURN_MODES:
            own = session_options(self.db.get_session(task["session_id"])).get("timeout_s")
            return float(own if own is not None else self.db.get_setting("chat_timeout_s") or 0)
        return float(self.db.get_setting("task_timeout_s") or 0)

    def _finish(self, receipt: str, status: str, result: str | None = None, error: str | None = None) -> None:
        task = self.db.get_task(receipt)
        if task is None:
            return
        # 结束时一并打上沟通标记（ADR 0063）：这时本轮用过的模型已全部记进 `models`。
        self.db.update_task(receipt, status=status, result=result, error=error, finished_at=time.time(),
                            **({"exchange": 1} if is_exchange(task, status) else {}))
        # A task session is one turn: when it ends, the background shells it
        # started die with it (ADR 0026). A conversation keeps its shells for
        # the turns still to come.
        if task["mode"] not in TURN_MODES:
            bgshell.schedule_kill(task["session_id"])
        data = {"status": status}
        if error:
            data["error"] = error
        self.emit(receipt, "status", data)
        event = self._done.pop(receipt, None)
        if event:
            event.set()
        parent = self._parent_of.get(receipt)
        if parent:
            self.emit(parent, "subtask_finished", {"child": receipt, "status": status})
        for dependent in self._dependents.pop(receipt, ()):
            self._settle(dependent)  # starts it, or skips it when this task did not succeed
        self._settle_next_turn(task["session_id"])  # a message that waited behind this turn

    def _all_final(self, receipts: set[str]) -> bool:
        for receipt in receipts:
            task = self.db.get_task(receipt)
            if task is not None and task["status"] not in FINAL_STATUSES:
                return False
        return True

    # -- trace events --------------------------------------------------------
    def emit(self, receipt: str, type_: str, data: dict) -> None:
        if type_ == "delta":
            # Streamed text is for whoever is watching right now; the complete
            # message is stored when the model call ends. Generated conclusions use
            # stored events, never this transient stream (ADR 0101).
            self._publish({"id": None, "task_id": receipt, "ts": time.time(), "type": type_, "data": data})
            return
        if self.db.get_task(receipt) is None:
            return  # its session was deleted while it was still winding down
        self._publish(self.db.add_event(receipt, type_, data))
        for listener in self.listeners:
            try:
                listener(receipt, type_, data)
            except Exception:
                log.exception("a trace listener failed on %s of %s", type_, receipt)
        if type_ == "status" and receipt in self._parent_of:
            # A task some turn started moved on: that turn's session shows it (ADR 0034).
            activity.changed(self._session(self._parent_of[receipt]))
        if type_ == "status":
            session_id = self._session(receipt)
            if session_id:
                self.db.update_session(session_id)  # bumps updated_at

    def _session(self, receipt: str) -> str | None:
        if receipt not in self._session_of:
            task = self.db.get_task(receipt)
            if task is None:
                return None
            self._session_of[receipt] = task["session_id"]
        return self._session_of[receipt]

    def _publish(self, event: dict) -> None:
        event["session_id"] = self._session(event["task_id"])
        for key in (event["task_id"], event["session_id"], "*"):
            for q in self._subs.get(key, ()):
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    pass  # a stalled panel connection must not block tasks

    def publish_client_notice(self, task_id: str, text: str) -> None:
        """Publish a transient assistant notice to live SSE subscribers only."""
        task = self.db.get_task(task_id) if task_id else None
        session_id = task["session_id"] if task else None
        event = {"id": None, "task_id": task_id or None, "session_id": session_id,
                 "ts": time.time(), "type": "assistant_notice", "data": {"text": text}}
        for key in (session_id, "*"):
            if not key:
                continue
            for q in self._subs.get(key, ()):
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    pass

    def publish_queue_changed(self) -> None:
        """Transient assistant_queue event: the pending queue changed, so the
        assistant tab re-reads its badge and dialog (ADR 0081). The queue is
        in memory only, so like activity_changed there is nothing to replay."""
        event = {"id": None, "task_id": None, "session_id": None, "ts": time.time(),
                 "type": "assistant_queue", "data": {}}
        for q in self._subs.get("*", ()):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                pass  # a stalled panel connection must not block the assistant

    def activity_changed(self, session_id: str) -> None:
        """Tell whoever watches the session that its activity is different now
        (ADR 0034): an unstored event, like streamed text, that makes a client
        read the list again. Callable from any thread: panel handlers that are
        plain functions run outside the loop."""
        event = {"id": None, "task_id": None, "session_id": session_id, "ts": time.time(),
                 "type": "activity", "data": {}}

        def push() -> None:
            # The session's watchers only: the all-tasks stream is about tasks.
            for q in self._subs.get(session_id, ()):
                try:
                    q.put_nowait(event)
                except asyncio.QueueFull:
                    pass

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(push)
            return
        push()

    def subscribe(self, key: str) -> asyncio.Queue:
        """Subscribe to one task's events, or to every task's with key '*'."""
        q: asyncio.Queue = asyncio.Queue(maxsize=5000)
        self._subs.setdefault(key, set()).add(q)
        return q

    def unsubscribe(self, key: str, q: asyncio.Queue) -> None:
        subs = self._subs.get(key)
        if subs:
            subs.discard(q)
            if not subs:
                del self._subs[key]
