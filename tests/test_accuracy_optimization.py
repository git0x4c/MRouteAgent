"""Tests for accuracy & reliability optimizations (#6-#10):
6. Tiered HTTP error cooldown (400/422, 429 Retry-After/backoff, 5xx backoff, 401/403 full) & per-model timeouts
7. Loop / doom-loop detection in Agent._loop
8. Enhanced edit (closest-match hint, compact diff), stale-read protection, and built-in grep
9. Full-timeline conclusion snapshot in TaskManager._conclusion_snapshot
10. Upgraded memory search (CJK unspaced segmentation, joint folder + general recall, hit_count ranking)
"""

from __future__ import annotations

import json
import os
import random
import shutil
import time

import httpx
import pytest
from starlette.testclient import TestClient

from conftest import FakeLLM, add_model, sse
from mrouteagent import llm
from mrouteagent.agent import Agent, LoopDetector
from mrouteagent.app import State, create_app
from mrouteagent.memory import Memory, expand_query_words, memory_tools
from mrouteagent.scheduler import Scheduler
from mrouteagent.tasks import TaskManager
from mrouteagent.tools import fs, search
from mrouteagent.tools.base import ToolContext, ToolError


def make_agent(db, fake: FakeLLM):
    return Agent(db, Scheduler(db, random.Random(0)), None, fake.client())


async def run_task(agent: Agent, cwd, instruction="work", task_id="t1", session_id="s1"):
    if agent.db.get_session(session_id) is None:
        agent.db.insert_session(session_id, str(cwd), "mcp")
    agent.db.insert_task(task_id, instruction, str(cwd), "", session_id, "task")
    events = []
    result = await agent.run(agent.db.get_task(task_id), lambda t, d: events.append((t, d)))
    return result, events


# -- 6. Tiered HTTP Cooldown & Per-Model Timeout Overrides -------------------

async def test_http_400_rotates_without_poisoning_model_globally(db, tmp_path):
    m1 = add_model(db, "m1", tier=1)
    add_model(db, "m2", tier=2)
    fake = FakeLLM({
        "m1": [httpx.Response(400, text="bad payload"), sse("m1 healthy on next task")],
        "m2": [sse("m2 rescued task 1")],
    })
    agent = make_agent(db, fake)
    res1, events1 = await run_task(agent, tmp_path, task_id="t1", session_id="s1")
    assert res1 == "m2 rescued task 1"
    assert db.get_model(m1)["cooldown_until"] == 0
    assert [d for t, d in events1 if t == "failover"] == [{"from": "fake/m1", "to": "fake/m2"}]

    # Next task can immediately pick m1 again because 400 did not cool it globally
    res2, _ = await run_task(agent, tmp_path, task_id="t2", session_id="s2")
    assert res2 == "m1 healthy on next task"


def test_tiered_cooldown_backoff_retry_after_and_reset(db):
    sched = Scheduler(db, random.Random(0))
    db.set_setting("cooldown_s", 3600)
    mid = add_model(db, "m", tier=1)

    # 400/422 -> 0s (no global cooldown)
    assert sched.mark_failed(mid, "bad req", status=400) == 0.0
    assert sched.mark_failed(mid, "unprocessable", status=422) == 0.0
    assert db.get_model(mid)["cooldown_until"] == 0

    # 429 with Retry-After header -> honors header
    t0 = time.time()
    until = sched.mark_failed(mid, "rate limited", status=429, retry_after=45.0)
    assert 40 <= until - t0 <= 50

    # Reset streak via record_success, then test exponential 429 backoff: 30s -> 60s -> 120s
    sched.record_success(mid)
    assert sched.cooldown_seconds(mid, status=429) == pytest.approx(30.0)
    assert sched.cooldown_seconds(mid, status=429) == pytest.approx(60.0)
    assert sched.cooldown_seconds(mid, status=429) == pytest.approx(120.0)

    # Reset streak, test 5xx exponential backoff: 60s -> 120s
    sched.record_success(mid)
    assert sched.cooldown_seconds(mid, status=503) == pytest.approx(60.0)
    assert sched.cooldown_seconds(mid, status=502) == pytest.approx(120.0)

    # 401 -> full cooldown_s
    sched.record_success(mid)
    assert sched.cooldown_seconds(mid, status=401) == pytest.approx(3600.0)


def test_per_model_timeouts_api_and_resolution(tmp_path):
    assert llm.model_timeouts({"first_token_timeout_s": 180, "idle_timeout_s": 60},
                              {"first_token_timeout_s": 60, "idle_timeout_s": 20}) == (180.0, 60.0)
    assert llm.model_timeouts({"first_token_timeout_s": None, "idle_timeout_s": None},
                              {"first_token_timeout_s": 60, "idle_timeout_s": 20}) == (60.0, 20.0)

    state = State(tmp_path / "data.db")
    headers = {"Authorization": f"Bearer {state.db.new_default_token}"}
    with TestClient(create_app(state), headers=headers) as client:
        pid = client.post("/api/providers", json={"name": "p", "base_url": "http://fake/v1"}).json()["id"]
        assert client.post("/api/models", json={
            "provider_id": pid, "model": "bad", "context_window": 32000, "first_token_timeout_s": 0,
        }).status_code == 400
        mid = client.post("/api/models", json={
            "provider_id": pid, "model": "reasoner", "context_window": 128000,
            "first_token_timeout_s": 180, "idle_timeout_s": 45,
        }).json()["id"]
        row = client.get("/api/models").json()[0]
        assert row["id"] == mid
        assert row["first_token_timeout_s"] == 180.0
        assert row["idle_timeout_s"] == 45.0


# -- 7. Loop Detection -------------------------------------------------------

def test_loop_detector_exact_repeat_error_streak_and_polling_exclusion():
    det = LoopDetector()
    # Polling tools never trigger exact_repeat
    for _ in range(5):
        assert det.record([("bash_output", '{"id":"bg_1"}', False)]) is None

    # 3 identical read calls trigger exact_repeat
    assert det.record([("read", '{"path":"a.py"}', False)]) is None
    assert det.record([("read", '{"path": "a.py"}', False)]) is None  # canonicalized JSON matches
    warn = det.record([("read", '{"path":"a.py"}', False)])
    assert warn == {"kind": "exact_repeat", "tool": "read", "count": 3}

    # 4 consecutive errors on edit (different args) trigger error_streak
    for i in range(3):
        assert det.record([("edit", json.dumps({"path": "a.py", "oldText": f"v{i}"}), True)]) is None
    warn2 = det.record([("edit", json.dumps({"path": "a.py", "oldText": "v3"}), True)])
    assert warn2 == {"kind": "error_streak", "tool": "edit", "count": 4}

    # Capped at max_warnings (2)
    for _ in range(5):
        assert det.record([("read", '{"path":"z.py"}', False)]) is None


async def test_loop_detection_injects_steering_nudge_in_agent_loop(db, tmp_path):
    (tmp_path / "a.txt").write_text("hello\n", encoding="utf-8")
    add_model(db, "m", context_window=32_000)
    call = {"name": "read", "arguments": {"path": "a.txt"}}
    fake = FakeLLM({"m": [
        sse(tool_calls=[call]),
        sse(tool_calls=[call]),
        sse(tool_calls=[call]),
        sse("recovered and done"),
    ]})
    result, events = await run_task(make_agent(db, fake), tmp_path)
    assert result == "recovered and done"
    warnings = [d for t, d in events if t == "loop_warning"]
    assert len(warnings) == 1 and warnings[0]["kind"] == "exact_repeat" and warnings[0]["tool"] == "read"
    # Final call received the steering nudge at the end of messages
    last_user = fake.requests[-1]["messages"][-1]
    assert last_user["role"] == "user" and "Loop detected" in last_user["content"]


# -- 8. Tool Enhancements: edit diff/hint, stale-read, built-in grep ---------

async def test_edit_returns_compact_diff_and_closest_match_hint(tmp_path):
    ctx = ToolContext(cwd=str(tmp_path), settings={})
    f = tmp_path / "demo.py"
    f.write_text("def greet(name):\n    msg = f'Hello {name}!'\n    return msg\n", encoding="utf-8")

    # Failed edit with near-miss gives closest-match snippet with line numbers
    with pytest.raises(ToolError) as exc:
        await fs.edit({"path": "demo.py", "edits": [
            {"oldText": "def greet(name):\n    msg = f'Hello {name}'\n    return msg", "newText": "pass"}
        ]}, ctx)
    assert "Closest match" in str(exc.value)
    assert "2\t    msg = f'Hello {name}!'" in str(exc.value)

    # Successful edit includes a compact unified diff
    out = await fs.edit({"path": "demo.py", "edits": [
        {"oldText": "    msg = f'Hello {name}!'", "newText": "    msg = f'Hi {name}!'"}
    ]}, ctx)
    assert "Successfully replaced 1 block(s)" in out
    assert "-    msg = f'Hello {name}!'" in out
    assert "+    msg = f'Hi {name}!'" in out


async def test_stale_read_blocks_overwrite_until_reread(tmp_path):
    ctx = ToolContext(cwd=str(tmp_path), settings={})
    f = tmp_path / "shared.py"
    f.write_text("x = 1\n", encoding="utf-8")

    await fs.read({"path": "shared.py"}, ctx)
    # Simulate another agent/process modifying the file on disk
    f.write_text("x = 999\ny = 2\n", encoding="utf-8")
    os.utime(f, (time.time() + 5, time.time() + 5))

    with pytest.raises(ToolError, match="modified on disk since you last read it"):
        await fs.edit({"path": "shared.py", "edits": [{"oldText": "x = 1", "newText": "x = 2"}]}, ctx)
    with pytest.raises(ToolError, match="modified on disk since you last read it"):
        await fs.write({"path": "shared.py", "content": "x = 2\n"}, ctx)

    # Re-reading refreshes fingerprint and allows edit
    await fs.read({"path": "shared.py"}, ctx)
    out = await fs.edit({"path": "shared.py", "edits": [{"oldText": "x = 999", "newText": "x = 1000"}]}, ctx)
    assert "Successfully replaced" in out
    assert "x = 1000" in f.read_text(encoding="utf-8")


async def test_builtin_grep_rg_and_python_fallback(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "src/app.py").write_text("alpha = 1\ndef find_me():\n    return 42\n", encoding="utf-8")
    (tmp_path / "src/other.txt").write_text("FIND_ME uppercase\n", encoding="utf-8")
    (tmp_path / "src/bin.dat").write_bytes(b"\x00\x01find_me\x00")
    (tmp_path / "node_modules/lib.js").write_text("find_me()\n", encoding="utf-8")
    ctx = ToolContext(cwd=str(tmp_path), settings={})

    # Test with whatever is on PATH (rg if installed, else Python)
    out = await search.grep({"pattern": "find_me", "glob": "*.py"}, ctx)
    assert "src/app.py:2:def find_me():" in out
    assert "node_modules" not in out and "bin.dat" not in out and "other.txt" not in out

    # Force pure-Python fallback path explicitly
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    out_py = await search.grep({"pattern": "find_me", "case_sensitive": False, "context": 1}, ctx)
    assert "src/app.py:2:def find_me():" in out_py
    assert "src/app.py-1-alpha = 1" in out_py
    assert "src/other.txt:1:FIND_ME uppercase" in out_py
    assert "node_modules" not in out_py and "bin.dat" not in out_py


# -- 9. Full-Timeline Conclusion Snapshot ------------------------------------

def test_conclusion_snapshot_preserves_early_timeline_and_modified_files(db, tmp_path):
    tm = TaskManager(db, Agent(db, Scheduler(db, random.Random(0))))
    task = {
        "id": "rcpt_long", "instruction": "Investigate and patch auth bug",
        "status": "cancelled", "started_at": time.time() - 120,
        "rounds": 10, "tool_calls": 10, "error": "",
    }
    events = []
    # Step 1 discovered root cause; Step 3 edited src/auth.py; Steps 4..10 did unrelated reads
    events.append({"type": "llm_call", "data": {
        "content": "Root cause confirmed: JWT expiry check was inverted in src/auth.py:42.",
        "tool_calls": [{"id": "c1", "name": "read", "arguments": '{"path": "src/auth.py"}'}],
    }})
    events.append({"type": "tool_result", "data": {"id": "c1", "name": "read", "output": "old read", "is_error": False}})
    events.append({"type": "llm_call", "data": {
        "content": "Patching src/auth.py now.",
        "tool_calls": [{"id": "c2", "name": "edit", "arguments": '{"path": "src/auth.py", "edits": []}'}],
    }})
    events.append({"type": "tool_result", "data": {"id": "c2", "name": "edit", "output": "ok", "is_error": False}})
    for i in range(3, 11):
        events.append({"type": "llm_call", "data": {
            "content": f"Checking extra file {i}.",
            "tool_calls": [{"id": f"c{i}", "name": "read", "arguments": json.dumps({"path": f"f{i}.py"})}],
        }})
        events.append({"type": "tool_result", "data": {
            "id": f"c{i}", "name": "read", "output": f"body {i}", "is_error": False,
        }})

    snap = tm._conclusion_snapshot(task, events)
    assert "<timeline_summary>" in snap
    assert "JWT expiry check was inverted" in snap
    assert "<modified_files>" in snap and "src/auth.py" in snap
    assert "<last_model_call>" in snap


# -- 10. Memory Search Upgrade -----------------------------------------------

async def test_memory_cjk_segmentation_joint_folder_recall_and_hit_ranking(tmp_path):
    mem = Memory(str(tmp_path / "data.db"))
    try:
        # Unspaced Chinese & mixed CJK/ASCII query expansion
        words = expand_query_words("用户部署Docker代理规范")
        assert "Docker" in words and any("部署" in w for w in words)

        g1 = mem.create("全局偏好：所有服务使用 Docker Compose 部署并通过 SSH 代理转发端口", "部署 代理 Docker", None, "s0")
        p1 = mem.create("MRouteAgent 项目的部署脚本位于 scripts/deploy.sh", "部署 MRouteAgent", "MRouteAgent", "s1")
        p2 = mem.create("无关项目的部署说明", "部署 other", "OtherRepo", "s2")

        # Direct Memory.search with unspaced Chinese query finds the entries!
        total, items = mem.search("用户部署代理端口")
        assert total >= 1 and g1["id"] in [i["id"] for i in items]

        # memory_search tool with folder_name recalls BOTH project & general (project boosted first), excluding OtherRepo
        search_tool = next(t for t in memory_tools(mem) if t.name == "memory_search")
        out = await search_tool.handler({"query": "部署", "folder_name": "MRouteAgent"},
                                        ToolContext(cwd="/w/MRouteAgent", settings={}))
        assert f"#{p1['id']}" in out and f"#{g1['id']}" in out
        assert f"#{p2['id']}" not in out
        assert out.index(f"#{p1['id']}") < out.index(f"#{g1['id']}")

        # strict_folder=True excludes general entries
        strict_out = await search_tool.handler({"query": "部署", "folder_name": "MRouteAgent", "strict_folder": True},
                                               ToolContext(cwd="/w/MRouteAgent", settings={}))
        assert f"#{p1['id']}" in strict_out and f"#{g1['id']}" not in strict_out

        # hit_count incremented when recalled via tool
        row = mem._conn.execute("SELECT hit_count FROM memories WHERE id = ?", (p1["id"],)).fetchone()
        assert row["hit_count"] >= 2
    finally:
        mem.close()
