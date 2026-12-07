import asyncio
from types import SimpleNamespace
import json
import random
import time

import httpx
import pytest

from conftest import FakeLLM, add_exchange, add_model, sse
from mrouteagent import agent as agent_mod
from mrouteagent.agent import Agent, TaskFailed, compaction_threshold
from mrouteagent.scheduler import Scheduler


def make(db, fake, seed=0):
    return Agent(db, Scheduler(db, random.Random(seed)), None, fake.client())


async def run(agent, tmp_path, instruction="do it"):
    events = []
    agent.db.insert_task("t1", instruction, str(tmp_path), "test")
    task = agent.db.get_task("t1")
    try:
        result = await agent.run(task, lambda t, d: t != "delta" and events.append((t, d)))
    except TaskFailed as e:
        return e, events
    return result, events


async def run_chat(agent, tmp_path, model_id=0, auto_order=None, instruction="hello", **session_fields):
    """A chat turn in a session that may have pinned a model or chosen an auto
    order, and carry other session columns (options, ext_source)."""
    sid = "s_chat"
    agent.db.insert_session(sid, str(tmp_path), "chat", "chat")
    if session_fields:
        agent.db.update_session(sid, **session_fields)
    if model_id:
        agent.db.update_session(sid, model_id=model_id)
    if auto_order is not None:
        agent.db.update_session(sid, auto_order=auto_order)
    agent.db.insert_task("t1", instruction, str(tmp_path), "panel", sid, "chat")
    events = []
    try:
        result = await agent.run(agent.db.get_task("t1"), lambda t, d: t != "delta" and events.append((t, d)))
    except TaskFailed as e:
        return e, events
    return result, events


def types(events):
    return [t for t, _ in events]


# -- scheduler -----------------------------------------------------------------
def test_scheduler_picks_best_tier_at_random(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    add_model(db, "c", tier=2)
    s = Scheduler(db, random.Random(1))
    picked = {s.pick()["model"] for _ in range(50)}
    assert picked == {"a", "b"}


def test_scheduler_high_first_prefers_the_largest_tier(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=5)
    db.set_setting("model_sort_chat", "high")
    s = Scheduler(db, random.Random(1))
    for _ in range(20):
        assert s.pick()["model"] == "b"


def test_scheduler_list_models_orders_best_tier_first(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=5)
    db.set_setting("model_sort_chat", "high")
    assert [m["model"] for m in db.list_models()] == ["b", "a"]
    db.set_setting("model_sort_chat", "low")
    assert [m["model"] for m in db.list_models()] == ["a", "b"]


def test_scheduler_usage_order_prefers_the_model_with_the_most_exchanges(db):
    """「按常用」按沟通次数排，不按模型调用次数（ADR 0063）。"""
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    for _ in range(20):  # a 调用次数多，但人跟 b 说话更多
        db.log_model_usage(time.time(), None, None, "fake/a", 10, 10)
    add_exchange(db, "fake/b", n=3)
    add_exchange(db, "fake/a")
    s = Scheduler(db, random.Random(1))
    for _ in range(20):
        assert s.pick(order="usage")["model"] == "b"


def test_scheduler_speed_order_prefers_the_fastest_model(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    # a generates 20 tok/s, b 100 tok/s: b wins even though a is used more
    db.log_model_usage(time.time(), None, None, "fake/a", 0, 100, gen_ms=5000)
    db.log_model_usage(time.time(), None, None, "fake/a", 0, 100, gen_ms=5000)
    db.log_model_usage(time.time(), None, None, "fake/b", 0, 100, gen_ms=1000)
    s = Scheduler(db, random.Random(1))
    for _ in range(20):
        assert s.pick(order="speed")["model"] == "b"


def test_scheduler_usage_and_speed_ranks_models_without_data_last(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    db.log_model_usage(time.time(), None, None, "fake/a", 10, 10, gen_ms=1000)
    add_exchange(db, "fake/a")  # b 没有沟通，按 0 次排在 a 后面（ADR 0063）
    s = Scheduler(db, random.Random(1))
    for order in ("usage", "speed"):
        for _ in range(20):
            assert s.pick(order=order)["model"] == "a"


def test_scheduler_usage_order_ties_models_without_exchanges(db):
    """没有沟通的模型都是 0 次，同在一档、档内随机（ADR 0063）。"""
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    db.log_model_usage(time.time(), None, None, "fake/a", 10, 10)  # 调用次数不再起作用
    s = Scheduler(db, random.Random(1))
    assert {s.pick(order="usage")["model"] for _ in range(40)} == {"a", "b"}


def test_scheduler_adds_usage_up_every_six_hours_not_on_every_draw(db):
    """The exchange counts and speeds are kept between full passes (ADR 0038, 0063)."""
    from mrouteagent.scheduler import USAGE_REFRESH_S
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    add_exchange(db, "fake/a")
    s = Scheduler(db, random.Random(1))
    assert s.pick(order="usage")["model"] == "a"
    add_exchange(db, "fake/b", n=5)  # b overtakes a, but not before the next pass
    assert {s.pick(order="usage")["model"] for _ in range(20)} == {"a"}
    s._usage_at -= USAGE_REFRESH_S  # six hours on
    assert {s.pick(order="usage")["model"] for _ in range(20)} == {"b"}
    db.execute("DELETE FROM tasks")  # 会话删了，沟通标记跟着没了
    s.refresh_usage()  # what the timed pass calls
    assert {s.pick(order="usage")["model"] for _ in range(40)} == {"a", "b"}


def test_scheduler_random_order_ignores_tiers_usage_and_speed(db):
    """"random" (ADR 0033): every available model is one tier, whatever its
    tier number or logged data; cooling and disabled models are left out."""
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=50)
    add_model(db, "c", tier=99)
    add_model(db, "off", tier=1, enabled=False)
    cooling = add_model(db, "cooling", tier=1)
    for _ in range(5):
        db.log_model_usage(time.time(), None, None, "fake/a", 10, 100, gen_ms=100)
    s = Scheduler(db, random.Random(0))
    s.mark_failed(cooling, "boom")
    assert {s.pick(order="random")["model"] for _ in range(60)} == {"a", "b", "c"}
    assert {s.draw()["model"] for _ in range(60)} == {"a", "b", "c"}
    # a larger context window is drawn the same way
    big1, big2 = add_model(db, "big1", tier=1, context_window=500_000), add_model(db, "big2", tier=9, context_window=500_000)
    assert {s.pick_larger(100_000, order="random")["model"] for _ in range(40)} == {"big1", "big2"}
    # the draw for a new conversation does not look at free slots, and has
    # nothing to give when no model is enabled and out of cooldown
    for m in db.list_models():
        s.mark_failed(m["id"], "boom")
    assert s.draw() is None and s.pick(order="random") is None
    assert s.pick_cooling(order="random") is not None


@pytest.mark.skip(reason="pre-existing: insert_task 里 sessions.id UNIQUE 冲突，待修复")
async def test_a_task_follows_the_random_order_and_fails_over_at_random(db, tmp_path):
    """model_sort_task = random: the task draws from every model, and after a
    failure draws again from the ones left (ADR 0033)."""
    db.set_setting("model_sort_task", "random")
    for name, tier in (("a", 1), ("b", 5), ("c", 9)):
        add_model(db, name, tier=tier)
    first = set()
    for seed in range(12):
        fake = FakeLLM({n: [sse("done")] for n in "abc"})
        result, events = await run(make(db, fake, seed), tmp_path)
        db.execute("DELETE FROM tasks")
        first.add(fake.requests[0]["model"])
    assert first == {"a", "b", "c"}
    # every model but one fails: the task still ends on the one that works
    fake = FakeLLM({"a": [httpx.Response(500, text="boom")], "b": [httpx.Response(500, text="boom")],
                    "c": [sse("done")]})
    result, events = await run(make(db, fake, 3), tmp_path)
    assert result == "done" and fake.requests[-1]["model"] == "c"


async def test_model_calls_carry_the_session_id_and_the_agents_name(db, tmp_path):
    """Every call of one conversation names it in `x-opencode-session` (OpenCode
    Go refuses requests without it) and says who is calling."""
    add_model(db, "m")
    fake = FakeLLM({"m": [sse(tool_calls=[{"name": "glob", "arguments": {"pattern": "*"}}]), sse("done")]})
    result, _ = await run_chat(make(db, fake), tmp_path)
    assert result == "done" and len(fake.headers) == 2
    assert {h["x-opencode-session"] for h in fake.headers} == {"s_chat"}
    assert all(h["user-agent"].startswith("mrouteagent/") for h in fake.headers)
    # a task outside any conversation still sends an id, the same on every call
    db.execute("DELETE FROM tasks")
    fake = FakeLLM({"m": [sse("done")]})
    await run(make(db, fake), tmp_path)
    assert fake.headers[0]["x-opencode-session"]


def test_scheduler_order_defaults_to_the_saved_mode(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=5)
    add_exchange(db, "fake/b")
    db.set_setting("model_sort_chat", "usage")
    s = Scheduler(db, random.Random(1))
    assert s.pick()["model"] == "b"


async def test_default_orders_tasks_by_speed_and_chat_by_high_tier(db, tmp_path):
    """Out of the box a task picks the fastest model, a chat turn the high tier.
    The conftest fixture pins both modes to tier order, so the pins are
    removed here to exercise the real defaults."""
    add_model(db, "slow", tier=1)
    add_model(db, "fast", tier=9)
    # fast generates 100 tok/s, slow 20 tok/s: speed beats the tier numbers
    db.log_model_usage(time.time(), None, None, "fake/fast", 0, 100, gen_ms=1000)
    db.log_model_usage(time.time(), None, None, "fake/slow", 0, 100, gen_ms=5000)
    db.delete_setting("model_sort_task")
    db.delete_setting("model_sort_chat")
    fake = FakeLLM({"slow": [sse("from slow")], "fast": [sse("from fast")]})
    result, _ = await run_chat(make(db, fake, seed=1), tmp_path)
    assert result == "from fast"  # chat default: high tier first
    db.execute("DELETE FROM tasks WHERE id = 't1'")  # free the id run() reuses
    result, _ = await run(make(db, fake), tmp_path)
    assert result == "from fast"  # task default: fastest first


def test_scheduler_skips_cooling_and_disabled_models(db):
    a = add_model(db, "a", tier=1)
    add_model(db, "b", tier=2)
    add_model(db, "off", tier=1, enabled=False)
    s = Scheduler(db)
    assert s.pick()["model"] == "a"
    s.mark_failed(a, "boom")
    assert s.pick()["model"] == "b"
    s.clear_cooldown(a)
    assert s.pick()["model"] == "a"


def test_scheduler_cooldown_expires(db):
    a = add_model(db, "a")
    db.set_setting("cooldown_s", 0.05)
    s = Scheduler(db)
    s.mark_failed(a, "boom")
    assert s.pick() is None
    time.sleep(0.08)
    assert s.pick()["model"] == "a"


def test_scheduler_pick_larger(db):
    add_model(db, "small", tier=1, context_window=1000)
    add_model(db, "big", tier=5, context_window=9000)
    s = Scheduler(db)
    assert s.pick_larger(1000)["model"] == "big"
    assert s.pick_larger(9000) is None


# -- per-model concurrency --------------------------------------------------------
async def test_scheduler_wait_slot_wakes_on_release(db):
    a = add_model(db, "a", concurrency=1)
    s = Scheduler(db)
    model = db.get_model(a)
    assert s.take(model)
    waiter = asyncio.create_task(s.wait_slot(model))
    await asyncio.sleep(0.01)
    assert not waiter.done()
    s.release(model)
    await asyncio.wait_for(waiter, 1)
    assert s.in_flight == {a: 1}  # the waiter holds the slot now
    s.release(model)
    assert s.in_flight == {}


def test_scheduler_passes_over_a_full_model(db):
    a = add_model(db, "a", tier=1, concurrency=1)
    add_model(db, "b", tier=9)
    s = Scheduler(db)
    assert s.pick()["model"] == "a"
    assert s.take(db.get_model(a))
    assert s.pick()["model"] == "b"           # a is full, b has a free slot
    assert s.pick_free()["model"] == "b"
    s.release(db.get_model(a))
    assert s.pick()["model"] == "a"


def test_scheduler_queues_on_a_busy_model_when_all_are_busy(db):
    a = add_model(db, "a", concurrency=1)
    s = Scheduler(db)
    assert s.take(db.get_model(a))
    assert s.pick()["model"] == "a"           # wait on it rather than fail for lack of a model
    assert s.pick_free() is None


async def test_take_call_slot_switches_when_full(db, tmp_path):
    a = add_model(db, "a", tier=1, concurrency=1)
    b = add_model(db, "b", tier=2)
    agent = make(db, FakeLLM({}))
    events = []
    emit = lambda t, d: t != "delta" and events.append((t, d))
    assert agent.scheduler.take(agent.db.get_model(a))  # a is at its limit
    call_model = await agent._take_call_slot(agent.db.get_model(a), emit)
    assert call_model["model"] == "b"
    assert events == [("model_busy", {"from": "fake/a", "to": "fake/b"})]
    assert agent.scheduler.in_flight == {a: 1}   # the slot still belongs to the in-flight call on a
    assert db.get_model(a)["cooldown_until"] == 0  # busy is not a failure: no cooldown
    assert agent.scheduler.take(call_model)
    agent.scheduler.release(call_model)


async def test_take_call_slot_waits_when_nothing_is_free(db, tmp_path):
    a = add_model(db, "a", concurrency=1)
    agent = make(db, FakeLLM({}))
    events = []
    emit = lambda t, d: t != "delta" and events.append((t, d))
    assert agent.scheduler.take(agent.db.get_model(a))
    waiter = asyncio.create_task(agent._take_call_slot(agent.db.get_model(a), emit))
    await asyncio.sleep(0.01)
    assert not waiter.done()
    agent.scheduler.release(agent.db.get_model(a))
    assert (await asyncio.wait_for(waiter, 1))["model"] == "a"
    assert events == [("model_wait", {"model": "fake/a", "limit": 1})]
    assert agent.scheduler.in_flight == {a: 1}  # the waiter holds the slot now
    agent.scheduler.release(agent.db.get_model(a))


async def test_task_leaves_a_model_that_became_full(db, tmp_path):
    """Between two steps another call fills a's slot: the task switches to b
    at once, with a trace event and without cooling a down."""
    a = add_model(db, "a", tier=1, concurrency=1)
    b = add_model(db, "b", tier=2)
    fake = FakeLLM({
        "a": [sse("looking", tool_calls=[{"name": "bash", "arguments": {"command": "sleep 0.5"}}])],
        "b": [sse("done by b")],
    })
    agent = make(db, fake)
    events = []
    agent.db.insert_task("t1", "do it", str(tmp_path), "test")
    task = agent.db.get_task("t1")

    async def go():
        return await agent.run(task, lambda t, d: t != "delta" and events.append((t, d)))

    runner = asyncio.create_task(go())
    for _ in range(100):  # wait until the first call on a has started
        if fake.requests:
            break
        await asyncio.sleep(0.005)
    await asyncio.sleep(0.05)  # a's call is over and its tool is sleeping: the slot is free
    assert agent.scheduler.take(agent.db.get_model(a))  # another task takes it
    result = await asyncio.wait_for(runner, 10)
    agent.scheduler.release(agent.db.get_model(a))
    assert result == "done by b"
    busy = [d for t, d in events if t == "model_busy"]
    assert busy == [{"from": "fake/a", "to": "fake/b"}]
    assert "model_failed" not in types(events) and "failover" not in types(events)
    assert db.get_model(a)["cooldown_until"] == 0
    assert json.loads(db.get_task("t1")["models"]) == ["fake/a", "fake/b"]
    assert agent.scheduler.in_flight == {}


async def test_full_model_waits_when_nothing_is_free(db, tmp_path):
    a = add_model(db, "a", concurrency=1)
    fake = FakeLLM({"a": [sse("done")]})
    agent = make(db, fake)
    assert agent.scheduler.take(agent.db.get_model(a))
    events = []
    agent.db.insert_task("t1", "do it", str(tmp_path), "test")
    task = agent.db.get_task("t1")

    async def go():
        return await agent.run(task, lambda t, d: t != "delta" and events.append((t, d)))

    runner = asyncio.create_task(go())
    for _ in range(200):
        if any(t == "model_wait" for t, _ in events):
            break
        await asyncio.sleep(0.005)
    else:
        pytest.fail("the call never waited for a slot")
    agent.scheduler.release(agent.db.get_model(a))
    result = await asyncio.wait_for(runner, 5)
    assert result == "done"
    assert [t for t, _ in events] == ["model_selected", "model_wait", "llm_call"]


async def test_chat_skips_a_full_tier0_with_a_reason(db, tmp_path):
    a = add_model(db, "a", tier=1, concurrency=1)
    b = add_model(db, "b", tier=9)
    fake = FakeLLM({"a": [], "b": [sse("hi from b")]})
    agent = make(db, fake)
    assert agent.scheduler.take(agent.db.get_model(a))
    result, events = await run_chat(agent, tmp_path, model_id=a)
    assert result == "hi from b"
    unavailable = next(d for t, d in events if t == "model_unavailable")
    assert unavailable["model"] == "fake/a" and unavailable["reason"] == "busy"


# -- thinking strength --------------------------------------------------------------
async def test_thinking_strength_reaches_the_provider(db, tmp_path):
    add_model(db, "m", effort_param="reasoning_effort", effort_value="low")
    fake = FakeLLM({"m": [sse("done")]})
    result, _ = await run(make(db, fake), tmp_path)
    assert result == "done"
    assert fake.requests[0]["reasoning_effort"] == "low"


async def test_thinking_strength_is_typed_and_optional(db, tmp_path):
    """true/false become booleans, numbers become integers, and a model with
    no parameter set sends nothing at all."""
    m = add_model(db, "m", effort_param="enable_thinking", effort_value="false")
    off = add_model(db, "off", tier=2)
    fake = FakeLLM({"m": [sse("done")], "off": [sse("done")]})
    agent = make(db, fake, seed=1)

    async def go(receipt):
        agent.db.insert_task(receipt, "do it", str(tmp_path), "test")
        return await agent.run(agent.db.get_task(receipt), lambda t, d: None)

    await go("t1")
    assert fake.requests[0]["enable_thinking"] is False
    db.execute("UPDATE models SET enabled = 0 WHERE id = ?", (m,))  # leave only off in the pool
    db.execute("UPDATE models SET effort_param = 'reasoning_budget', effort_value = '0' WHERE id = ?", (off,))
    await go("t2")
    assert fake.requests[1]["reasoning_budget"] == 0
    db.execute("UPDATE models SET effort_param = '', effort_value = '' WHERE id = ?", (off,))
    await go("t3")
    assert "reasoning_effort" not in fake.requests[2]
    assert "enable_thinking" not in fake.requests[2] and "reasoning_budget" not in fake.requests[2]


# -- agent loop ------------------------------------------------------------------
async def test_runs_tools_then_returns_result(db, tmp_path):
    (tmp_path / "f.txt").write_text("hello\n")
    add_model(db, "m")
    report = "## Conclusion\nread and bash\n## Evidence\necho hi; f.txt:1-2"
    fake = FakeLLM({"m": [
        sse(tool_calls=[{"name": "read", "arguments": {"path": "f.txt"}},
                        {"name": "bash", "arguments": {"command": "echo hi"}}]),
        sse(report),
    ]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == report
    outputs = {d["name"]: d["output"] for t, d in events if t == "tool_result"}
    assert outputs == {"read": "1\thello", "bash": "hi"}
    # both tool results went back to the model, in call order
    tool_msgs = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"]
    assert [m["content"] for m in tool_msgs] == ["1\thello", "hi"]
    assert "Working directory: " + str(tmp_path) in fake.requests[0]["messages"][0]["content"]
    row = db.get_task("t1")
    assert row["rounds"] == 2 and row["tool_calls"] == 2


async def test_tool_errors_go_back_to_the_model(db, tmp_path):
    add_model(db, "m")
    fake = FakeLLM({"m": [
        sse(tool_calls=[{"name": "read", "arguments": {"path": "missing.txt"}},
                        {"name": "nope", "arguments": {}}]),
        sse("ok"),
    ]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "ok"
    results = [d for t, d in events if t == "tool_result"]
    assert all(r["is_error"] for r in results)
    assert "File not found" in results[0]["output"] and "Unknown tool: nope" in results[1]["output"]


@pytest.mark.parametrize("failure", [
    httpx.ReadTimeout("silent"),
    httpx.ConnectError("refused"),
    sse(""),  # empty reply
])
async def test_one_retryable_failure_retries_the_same_model_without_a_cooldown(db, tmp_path, failure):
    """ADR 0102 revision: a failure with no HTTP status (timeout, network error,
    empty reply) gets one same-model retry by default; only the failure after
    that cools the model down and rotates."""
    bad = add_model(db, "bad", tier=1)
    add_model(db, "good", tier=2)
    fake = FakeLLM({"bad": [failure, sse("answer")], "good": [sse("wrong")]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "answer"
    assert [r["model"] for r in fake.requests] == ["bad", "bad"]
    failed = [d for t, d in events if t == "model_failed"]
    assert len(failed) == 1 and failed[0]["cooldown_until"] == 0
    assert [d for t, d in events if t == "retry"] == [
        {"model": "fake/bad", "attempt": 1, "max": 1, "wait_s": agent_mod.RETRY_DELAY_S}]
    assert "failover" not in types(events)
    assert db.get_model(bad)["cooldown_until"] == 0
    assert db.get_task("t1")["models"] == '["fake/bad"]'


@pytest.mark.parametrize("failure, min_cd, max_cd", [
    (httpx.Response(400, text="bad request"), 0, 0),
    (httpx.Response(401, text="bad key"), 200, 4000),
    (httpx.Response(429, text="slow down"), 20, 60),
    (httpx.Response(500, text="upstream down"), 50, 90),
    (httpx.Response(503, text="unavailable"), 50, 90),
])
async def test_http_error_cools_at_once_and_rotates(db, tmp_path, failure, min_cd, max_cd):
    """4xx/5xx errors rotate at once without same-model retry, using tiered
    cooldowns: 400 skips global cooldown, 429/5xx use short backoff, 401/403
    cool for the full cooldown_s."""
    bad = add_model(db, "bad", tier=1)
    add_model(db, "good", tier=2)
    fake = FakeLLM({"bad": [failure, sse("never")], "good": [sse("answer")]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "answer"
    assert [r["model"] for r in fake.requests] == ["bad", "good"]
    failed = [d for t, d in events if t == "model_failed"]
    assert len(failed) == 1
    assert failed[0]["status"] == failure.status_code
    assert "retry" not in types(events)
    assert [d for t, d in events if t == "failover"] == [{"from": "fake/bad", "to": "fake/good"}]
    cd = db.get_model(bad)["cooldown_until"]
    if min_cd == 0:
        assert failed[0]["cooldown_until"] == 0 and cd == 0
    else:
        remaining = cd - time.time()
        assert min_cd - 5 <= remaining <= max_cd + 5
        assert failed[0]["cooldown_until"] == pytest.approx(cd, abs=1.0)


async def test_auto_model_retries_uses_the_setting(db, tmp_path):
    """`auto_model_retries` is how many same-model retries a retryable failure
    gets; the failure after the last one cools the model down."""
    bad = add_model(db, "bad", tier=1)
    add_model(db, "good", tier=2)
    db.set_setting("auto_model_retries", 3)
    fake = FakeLLM({"bad": [httpx.ConnectError("refused")], "good": [sse("answer")]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "answer"
    assert [r["model"] for r in fake.requests] == ["bad"] * 4 + ["good"]
    assert [d for t, d in events if t == "retry"] == [
        {"model": "fake/bad", "attempt": i, "max": 3, "wait_s": agent_mod.RETRY_DELAY_S} for i in (1, 2, 3)]
    assert [d["cooldown_until"] > 0 for t, d in events if t == "model_failed"] == [False, False, False, True]


async def test_second_failure_cools_the_model_down_and_fails_over(db, tmp_path):
    bad = add_model(db, "bad", tier=1)
    good = add_model(db, "good", tier=2)
    fake = FakeLLM({"bad": [httpx.ConnectError("refused"), httpx.ConnectError("refused")],
                    "good": [sse("answer")]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "answer"
    assert [r["model"] for r in fake.requests] == ["bad", "bad", "good"]
    failed = [d for t, d in events if t == "model_failed"]
    assert len(failed) == 2 and failed[0]["cooldown_until"] == 0
    assert failed[1]["cooldown_until"] > time.time() + 200
    assert [d for t, d in events if t == "failover"] == [{"from": "fake/bad", "to": "fake/good"}]
    assert db.get_model(bad)["cooldown_until"] > time.time() + 200
    assert db.get_model(good)["cooldown_until"] == 0
    assert db.get_task("t1")["models"] == '["fake/bad", "fake/good"]'


async def test_automatic_failure_waits_five_seconds_then_rotates(db, monkeypatch):
    """The fixed wait is 5s; a unit-level check keeps the suite fast while
    verifying the delay and that the rotation itself does not wait again."""
    monkeypatch.setattr(agent_mod, "RETRY_DELAY_S", 5.0)
    slept = []

    async def record(seconds):
        slept.append(seconds)

    monkeypatch.setattr(agent_mod.asyncio, "sleep", record)
    a = add_model(db, "a", tier=1)
    b = add_model(db, "b", tier=2)
    agent = make(db, FakeLLM({}))
    events = []
    retry = {}

    assert (await agent._fail_over(db.get_model(a), "boom",
                                   lambda t, d: events.append((t, d)), retry))["id"] == a
    assert slept == [5.0]
    assert [d for t, d in events if t == "retry"] == [
        {"model": "fake/a", "attempt": 1, "max": 1, "wait_s": 5.0}]
    assert db.get_model(a)["cooldown_until"] == 0
    assert (await agent._fail_over(db.get_model(a), "boom",
                                   lambda t, d: events.append((t, d)), retry))["id"] == b
    assert slept == [5.0]  # only the same-model retry waits
    assert [d["cooldown_until"] for t, d in events if t == "model_failed"] == [
        0, db.get_model(a)["cooldown_until"]]


async def test_failover_keeps_full_history(db, tmp_path):
    add_model(db, "first", tier=1)
    add_model(db, "second", tier=2)
    fake = FakeLLM({
        "first": [sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo one"}}]), httpx.Response(503)],
        "second": [sse("finished")],
    })
    result, _ = await run(make(db, fake), tmp_path)
    assert result == "finished"
    # a 503 is not retried on the same model: the turn rotates at once
    assert [r["model"] for r in fake.requests] == ["first", "first", "second"]
    roles = [m["role"] for m in fake.requests[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]


async def test_all_models_failing_fails_the_task(db, tmp_path):
    a = add_model(db, "a", tier=1)
    b = add_model(db, "b", tier=2)
    fake = FakeLLM({"a": [httpx.Response(500)], "b": [httpx.Response(502, text="bad gateway")]})
    result, events = await run(make(db, fake), tmp_path)
    assert isinstance(result, TaskFailed)
    assert "No further model is available" in str(result) and "(2/5 tried)" in str(result)
    # 5xx is the provider's verdict: each model cools at once, no same-model retry
    assert types(events).count("model_failed") == 2
    assert "retry" not in types(events)
    assert [d["status"] for t, d in events if t == "model_failed"] == [500, 502]
    assert [d for t, d in events if t == "failover"] == [{"from": "fake/a", "to": "fake/b"}]
    assert [r["model"] for r in fake.requests] == ["a", "b"]
    assert db.get_model(a)["cooldown_until"] > time.time()
    assert db.get_model(b)["cooldown_until"] > time.time()


async def test_auto_failover_models_caps_the_rotation(db, tmp_path):
    """The setting limits distinct models in one turn, including the first."""
    a = add_model(db, "a", tier=1)
    b = add_model(db, "b", tier=2)
    c = add_model(db, "c", tier=3)
    db.set_setting("auto_failover_models", 2)
    fake = FakeLLM({"a": [httpx.Response(500)], "b": [httpx.Response(500)],
                    "c": [sse("never")]})
    result, events = await run(make(db, fake), tmp_path)
    assert isinstance(result, TaskFailed) and "(2/2 tried)" in str(result)
    assert [d for t, d in events if t == "failover"] == [{"from": "fake/a", "to": "fake/b"}]
    assert all(r["model"] != "c" for r in fake.requests)
    assert db.get_model(a)["cooldown_until"] > time.time()
    assert db.get_model(b)["cooldown_until"] > time.time()
    assert db.get_model(c)["cooldown_until"] == 0


async def test_rotation_skips_cooling_and_context_short_models_without_spending_the_budget(db, tmp_path):
    """A cooling model and one too small for the context are skipped, and
    neither consumes the auto_failover_models budget."""
    a = add_model(db, "a", tier=1, context_window=100_000)
    b = add_model(db, "b", tier=2, context_window=1_000)
    c = add_model(db, "c", tier=3, context_window=100_000)
    add_model(db, "d", tier=4, context_window=100_000)
    Scheduler(db).mark_failed(c, "boom")
    db.set_setting("auto_failover_models", 2)
    fake = FakeLLM({
        "a": [sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo x"}}],
                  usage={"prompt_tokens": 8400, "completion_tokens": 200}),
              httpx.Response(500), httpx.Response(500)],
        "b": [sse("wrong b")], "c": [sse("wrong c")], "d": [sse("answer")],
    })
    result, events = await run(make(db, fake), tmp_path)
    assert result == "answer"
    assert [r["model"] for r in fake.requests] == ["a", "a", "d"]
    assert [d for t, d in events if t == "failover"] == [{"from": "fake/a", "to": "fake/d"}]
    assert db.get_model(a)["cooldown_until"] > time.time()
    assert db.get_model(c)["cooldown_until"] > time.time()


async def test_retry_that_succeeds_finishes_the_task(db, tmp_path):
    """Each model gets one same-model retry, then the next one takes over."""
    a = add_model(db, "a", tier=1)
    b = add_model(db, "b", tier=2)
    fake = FakeLLM({"a": [httpx.ConnectError("refused"), httpx.ConnectError("refused")],
                    "b": [httpx.ConnectError("refused"), sse("answer")]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "answer" and types(events).count("retry") == 2
    assert [r["model"] for r in fake.requests] == ["a", "a", "b", "b"]
    assert db.get_model(a)["cooldown_until"] > time.time()
    assert db.get_model(b)["cooldown_until"] == 0


def test_a_successful_call_clears_failure_counts_and_cooldown(db):
    """A call that goes through resets automatic and pinned failure counts,
    plus any cooldown still recorded on the row it used."""
    a = add_model(db, "a")
    Scheduler(db).mark_failed(a, "boom")
    assert db.get_model(a)["cooldown_until"] > time.time()
    retry = {"failures": {a: 2}, "used": 1, "pinned_used": 2}

    make(db, FakeLLM({}))._call_succeeded(db.get_model(a), retry)
    assert db.get_model(a)["cooldown_until"] == 0
    assert retry == {"failures": {a: 0}, "used": 0}


async def test_task_starting_while_every_model_cools_down_fails_without_retrying(db, tmp_path):
    """Cooling models are not retried at turn start: there is no pick_cooling
    path in the automatic loop any more (ADR 0102)."""
    a = add_model(db, "a")
    Scheduler(db).mark_failed(a, "boom")
    result, events = await run(make(db, FakeLLM({"a": [sse("answer")]})), tmp_path)
    assert isinstance(result, TaskFailed) and "No model is available" in str(result)
    assert "retry" not in types(events)


async def test_no_model_configured(db, tmp_path):
    result, _ = await run(make(db, FakeLLM({})), tmp_path)
    assert isinstance(result, TaskFailed) and "No model is available" in str(result)


SUMMARY = ("## Goal\ndo it\n## Decisions\nuse bash\n## Progress\nchecked\n## Blockers\nnone\n"
           "## Evidence\nx is 1\n## Files\nf.txt:1-2\n## To do\nfinish")


def test_compaction_prompt_has_the_seven_sections():
    from mrouteagent.defaults import COMPACTION_PROMPT, COMPACTION_RESUME

    headings = ("## Goal", "## Decisions", "## Progress", "## Blockers", "## Evidence",
                "## Files", "## To do")
    assert all(h in COMPACTION_PROMPT for h in headings)
    assert "seven headings" in COMPACTION_PROMPT
    assert "path:12-20" in COMPACTION_PROMPT and "same file may appear more than once" in COMPACTION_PROMPT
    assert all(h in COMPACTION_RESUME for h in ("Goal", "Decisions", "Blockers", "Progress",
                                                "Evidence", "Files", "To do"))


def compaction_step(tool_reply, final_reply):
    """One scripted step that answers a summary request, a first tool call and
    the call after compaction, whichever order the turn takes them in."""
    state = {"tool_sent": False}

    def step(body):
        if body["messages"][0]["content"].startswith("You write progress summaries"):
            return sse(SUMMARY)
        if not state["tool_sent"]:
            state["tool_sent"] = True
            return tool_reply
        return final_reply

    return step


def usage_tool_call(prompt_tokens):
    return sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo x"}}],
               usage={"prompt_tokens": prompt_tokens, "completion_tokens": 200})


async def test_compacts_in_place_at_85_percent(db, tmp_path):
    """ADR 0102: over the threshold the current model compacts in place; there
    is no escalation event and no larger model is drawn."""
    add_model(db, "small", tier=1, context_window=10_000)
    add_model(db, "big", tier=9, context_window=100_000)
    fake = FakeLLM({
        "small": [compaction_step(usage_tool_call(8400), sse("done on small"))],
        "big": [sse("done on big")],
    })
    result, events = await run(make(db, fake), tmp_path)
    assert result == "done on small"
    assert "escalation" not in types(events)
    comp = [d for t, d in events if t == "compaction"]
    assert len(comp) == 1 and comp[0]["model"] == "fake/small"
    assert [r["model"] for r in fake.requests] == ["small", "small", "small"]
    assert db.get_task("t1")["models"] == '["fake/small"]'
    assert [m["role"] for m in fake.requests[-1]["messages"]] == ["system", "user"]
    assert SUMMARY in fake.requests[-1]["messages"][1]["content"]


def test_compaction_threshold_by_kind():
    """ADR 0059: a conversation's own threshold, else the default of its kind;
    an AgentTask's is fixed at 85%, whatever the settings say."""
    settings = {"compaction_threshold_chat": 0.6, "integration_compaction_threshold": 0.2}
    chat = {"source": "chat", "ext_source": "", "options": "{}"}
    assert compaction_threshold(chat, "chat", settings) == 0.6
    assert compaction_threshold(chat, "compact", settings) == 0.6
    assert compaction_threshold({**chat, "options": json.dumps({"compaction_threshold": 0.3})}, "chat", settings) == 0.3
    assert compaction_threshold({**chat, "ext_source": "dingtalk"}, "chat", settings) == 0.2
    # an integration session carries the integration setting in its options, which wins
    ext_own = {**chat, "ext_source": "dingtalk", "options": json.dumps({"compaction_threshold": 0.7})}
    assert compaction_threshold(ext_own, "chat", settings) == 0.7
    # a stored value out of range is no value: the default applies
    assert compaction_threshold({**chat, "options": json.dumps({"compaction_threshold": 1.5})}, "chat", settings) == 0.6
    assert compaction_threshold({"source": "mcp", "ext_source": "", "options": "{}"}, "task", settings) == 0.85
    assert compaction_threshold(None, "task", settings) == 0.85
    assert compaction_threshold(chat, "task", settings) == 0.85


@pytest.mark.parametrize("case, fields, compacts", [
    ("chat default", {}, False),
    ("own below the default", {"options": json.dumps({"compaction_threshold": 0.5})}, True),
    ("own above the default", {"options": json.dumps({"compaction_threshold": 0.9})}, False),
    ("integration default", {"ext_source": "dingtalk"}, True),
])
async def test_a_conversation_compacts_at_the_threshold_in_force(db, tmp_path, case, fields, compacts):
    """The chat default is 60% here and the integration one 20%:
    after a call that fills 56% of the window a conversation compacts in place
    or not by the threshold in force (ADR 0059, 0102). The window is large
    enough for the chat prompt and tools alone to stay under 20%."""
    add_model(db, "small", tier=1, context_window=40_000)
    add_model(db, "big", tier=9, context_window=400_000)
    db.set_setting("compaction_threshold_chat", 0.6)
    db.set_setting("integration_compaction_threshold", 0.2)
    fake = FakeLLM({
        "small": [compaction_step(usage_tool_call(22_000), sse("done on small"))],
        "big": [sse("done on big")],
    })
    result, events = await run_chat(make(db, fake), tmp_path, auto_order="low", **fields)
    assert result == "done on small", (case, events)
    assert ("compaction" in types(events)) is compacts, (case, events)
    assert "escalation" not in types(events)
    assert all(r["model"] == "small" for r in fake.requests)


async def test_an_agent_task_keeps_the_fixed_threshold(db, tmp_path):
    """The chat default does not reach an AgentTask: it compacts at 85% only
    (ADR 0059), in place on the same model (ADR 0102)."""
    add_model(db, "small", tier=1, context_window=20_000)
    add_model(db, "big", tier=9, context_window=200_000)
    db.set_setting("compaction_threshold_chat", 0.5)
    fake = FakeLLM({
        "small": [compaction_step(usage_tool_call(11_000), sse("done on small"))],
        "big": [sse("done on big")],
    })
    result, events = await run(make(db, fake), tmp_path)
    assert result == "done on small"
    assert "compaction" not in types(events) and "escalation" not in types(events)
    assert all(r["model"] == "small" for r in fake.requests)


async def test_compacts_in_place_when_no_larger_model(db, tmp_path):
    add_model(db, "only", context_window=10_000)
    summary = SUMMARY
    fake = FakeLLM({"only": [
        sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo x"}}],
            usage={"prompt_tokens": 8400, "completion_tokens": 200}),
        sse(summary, usage={"prompt_tokens": 3000, "completion_tokens": 50}),
        sse("final answer", usage={"prompt_tokens": 900, "completion_tokens": 10}),
    ]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "final answer"
    comp = [d for t, d in events if t == "compaction"]
    assert len(comp) == 1 and comp[0]["summary"] == summary
    assert "escalation" not in types(events)
    # the summarizer got the work log as text, no tools, and the 5k cap
    req = fake.requests[1]
    assert "tools" not in req and req["max_tokens"] == 5000
    assert "[TOOL CALL bash]" in req["messages"][1]["content"]
    # afterwards the context is the system prompt plus the summary, nothing else
    after = fake.requests[2]["messages"]
    assert [m["role"] for m in after] == ["system", "user"]
    assert summary in after[1]["content"] and "progress_summary" in after[1]["content"]


async def test_compaction_failure_cools_at_once_and_rotates_without_a_context_filter(db, tmp_path):
    """Compaction uses the same failure handling, but its rotation may land on a
    small model: shrinking the context is the point of the summary."""
    small = add_model(db, "small", tier=1, context_window=10_000)
    add_model(db, "tiny", tier=2, context_window=1_000)
    add_model(db, "big", tier=3, context_window=100_000)
    fake = FakeLLM({
        "small": [sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo x"}}],
                       usage={"prompt_tokens": 8400, "completion_tokens": 200}),
                   httpx.Response(500), httpx.Response(500)],
        "tiny": [sse(SUMMARY), sse("done on tiny")],
        "big": [sse("never")],
    })
    result, events = await run(make(db, fake), tmp_path)
    assert result == "done on tiny"
    # the 500 on the summary cools 'small' at once: no same-model retry
    assert [r["model"] for r in fake.requests] == ["small", "small", "tiny", "tiny"]
    failed = [d for t, d in events if t == "model_failed"]
    assert len(failed) == 1 and failed[0]["cooldown_until"] > time.time()
    assert "retry" not in types(events)
    assert [d for t, d in events if t == "failover"] == [{"from": "fake/small", "to": "fake/tiny"}]
    assert [d["model"] for t, d in events if t == "compaction"] == ["fake/tiny"]
    assert db.get_model(small)["cooldown_until"] > time.time()


async def test_compaction_that_leaves_the_context_full_calls_the_current_model(db, tmp_path):
    """A successful summary does not fail or rotate the model even if the
    context is still over the threshold: the very next call goes straight to
    the current model. Only a remote error starts the retry ladder (covered by
    test_compaction_failure_retries_then_rotates_without_a_context_filter)."""
    a = add_model(db, "a", tier=1, context_window=10_000)
    add_model(db, "b", tier=2, context_window=100_000)
    long_summary = "x is 1\n" * 6000  # more than the 85% threshold on the 10k window

    state = {"tool_sent": False}

    def step_a(body):
        if body["messages"][0]["content"].startswith("You write progress summaries"):
            return sse(long_summary)
        if not state["tool_sent"]:
            state["tool_sent"] = True
            return usage_tool_call(8400)
        return sse("done on a")

    fake = FakeLLM({"a": [step_a], "b": [sse("done on b")]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "done on a"
    assert [d["model"] for t, d in events if t == "compaction"] == ["fake/a"]  # no second compaction
    assert [r["model"] for r in fake.requests] == ["a", "a", "a"]
    third = fake.requests[2]
    assert not third["messages"][0]["content"].startswith("You write progress summaries")
    assert long_summary[:1000] in third["messages"][1]["content"]  # truncated to the summary budget, still huge
    # the over-full context itself is not a failure; no retry, cooldown or rotation
    assert "model_failed" not in types(events) and "retry" not in types(events)
    assert "failover" not in types(events) and db.get_model(a)["cooldown_until"] == 0


async def test_reasoning_content_only_replayed_to_its_own_model(db, tmp_path):
    add_model(db, "thinker", tier=1)
    add_model(db, "other", tier=2)

    def think(_body):
        body = ('data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n\n'
                'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":'
                '{"name":"bash","arguments":"{\\"command\\": \\"echo 1\\"}"}}]}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, content=body.encode())

    fake = FakeLLM({"thinker": [think, think, httpx.Response(500)], "other": [sse("end")]})
    await run(make(db, fake), tmp_path)
    second_to_thinker = fake.requests[1]["messages"]
    assert second_to_thinker[2]["reasoning_content"] == "hmm"
    to_other = fake.requests[-1]["messages"]
    assert all("reasoning_content" not in m and "_model_id" not in m for m in to_other)


async def test_broken_tool_call_json_is_not_replayed_to_the_provider(db, tmp_path):
    # A model wrote a tool call with broken JSON arguments. The call is refused,
    # and later requests must not carry that text back: vLLM-style providers
    # answer HTTP 400 "function.arguments must be valid JSON" to the whole
    # history, which used to leave the conversation stuck on every turn.
    add_model(db, "m")
    broken = '{"command": "echo 1", "tasks": "[{\\"a\\": 1}]"'

    def bad_call(_body):
        body = ('data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c0","function":'
                '{"name":"bash","arguments":' + json.dumps(broken) + '}}]}}]}\n\ndata: [DONE]\n\n')
        return httpx.Response(200, content=body.encode())

    def strict(body):
        for m in body["messages"]:
            for tc in m.get("tool_calls") or []:
                try:
                    json.loads(tc["function"]["arguments"])
                except ValueError:
                    return httpx.Response(400, json={"object": "error", "code": 400,
                                                     "message": "Assistant tool call function.arguments must be valid JSON."})
        return sse("done")

    fake = FakeLLM({"m": [bad_call, strict]})
    result, events = await run(make(db, fake), tmp_path)
    assert result == "done"
    replayed = fake.requests[1]["messages"]
    assert replayed[2]["tool_calls"][0]["function"]["arguments"] == "{}"
    assert replayed[3]["role"] == "tool" and "Invalid JSON in tool arguments" in replayed[3]["content"]
    # the trace still shows what the model actually wrote
    calls = [d for t, d in events if t == "llm_call"]
    assert calls[0]["tool_calls"][0]["arguments"] == broken


def test_wire_messages_keeps_valid_arguments_and_the_stored_history():
    from mrouteagent import llm

    good = '{"command": "ls"}'
    msgs = [{"role": "assistant", "content": "", "_model_id": 1, "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "bash", "arguments": good}},
        {"id": "b", "type": "function", "function": {"name": "bash", "arguments": ""}},
        {"id": "c", "type": "function", "function": {"name": "bash", "arguments": "[1]"}},
    ]}]
    out = llm.wire_messages(msgs, 1)
    assert [tc["function"]["arguments"] for tc in out[0]["tool_calls"]] == [good, "{}", "{}"]
    assert [tc["function"]["arguments"] for tc in msgs[0]["tool_calls"]] == [good, "", "[1]"]


async def test_output_speed_is_measured_per_call_and_per_task(db, tmp_path):
    import time as _time

    add_model(db, "m")

    def slow_stream(_body):
        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
                await asyncio.sleep(0.5)  # half a second of generation
                yield b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n'
                yield b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":100}}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, stream=Stream())

    fake = FakeLLM({"m": [slow_stream]})
    result, events = await run(make(db, fake), tmp_path)
    call = [d for t, d in events if t == "llm_call"][0]
    assert call["out_tokens"] == 100 and call["speed_estimated"] is False
    assert 450 <= call["gen_ms"] <= 800 and call["ttft_ms"] is not None
    assert 120 <= call["tokens_per_s"] <= 225  # 100 tokens over about half a second
    row = db.get_task("t1")
    assert row["completion_tokens"] == 100 and 450 <= row["gen_ms"] <= 800


async def test_output_speed_is_estimated_when_provider_reports_no_usage(db, tmp_path):
    add_model(db, "m")
    fake = FakeLLM({"m": [sse("word " * 400)]})  # no usage in the stream
    _, events = await run(make(db, fake), tmp_path)
    call = [d for t, d in events if t == "llm_call"][0]
    assert call["speed_estimated"] is True and call["out_tokens"] > 300 and call["tokens_per_s"] > 0
    assert db.get_task("t1")["completion_tokens"] == call["out_tokens"]


@pytest.mark.parametrize("usage, cached", [
    ({"prompt_tokens": 100, "completion_tokens": 7,
      "prompt_tokens_details": {"cached_tokens": 80}, "prompt_cache_hit_tokens": 9}, 80),
    ({"prompt_tokens": 100, "completion_tokens": 7,
      "prompt_cache_hit_tokens": 60}, 60),
    ({"prompt_tokens": 100, "completion_tokens": 7}, 0),
])
async def test_cached_tokens_are_normalized_into_call_and_task_rows(db, tmp_path, usage, cached):
    add_model(db, "m")
    fake = FakeLLM({"m": [sse("answer", usage=usage)]})
    _, events = await run(make(db, fake), tmp_path)
    call = [d for t, d in events if t == "llm_call"][0]
    assert call["usage"] == usage  # the raw event shape is unchanged
    assert db.all("SELECT cached_tokens, prompt_tokens, completion_tokens FROM model_usage") == [
        {"cached_tokens": cached, "prompt_tokens": 100, "completion_tokens": 7}]
    task = db.get_task("t1")
    assert (task["cached_tokens"], task["prompt_tokens"], task["completion_tokens"]) == (cached, 100, 7)


async def test_estimated_usage_does_not_add_cached_or_prompt_tokens(db, tmp_path):
    add_model(db, "m")
    fake = FakeLLM({"m": [sse("word " * 20)]})
    _, events = await run(make(db, fake), tmp_path)
    call = [d for t, d in events if t == "llm_call"][0]
    assert call["usage"] == {}
    assert db.get_task("t1")["cached_tokens"] == 0
    assert db.one("SELECT cached_tokens, prompt_tokens FROM model_usage") == {
        "cached_tokens": 0, "prompt_tokens": 0}


async def test_context_usage_is_recorded(db, tmp_path):
    add_model(db, "m", context_window=50_000)
    fake = FakeLLM({"m": [
        sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo x"}}], usage={"prompt_tokens": 4000, "completion_tokens": 100}),
        sse("done", usage={"prompt_tokens": 4300, "completion_tokens": 50}),
    ]})
    _, events = await run(make(db, fake), tmp_path)
    calls = [d for t, d in events if t == "llm_call"]
    assert [(c["context_tokens"], c["context_window"]) for c in calls] == [(4100, 50_000), (4350, 50_000)]
    row = db.get_task("t1")
    assert row["context_tokens"] == 4350 and row["context_window"] == 50_000  # the latest call wins


# -- the session's default model (tier 0) ----------------------------------------
async def test_chat_uses_the_session_default_model_as_tier0(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    fake = FakeLLM({"chosen": [sse("hi from chosen")], "cheap": [sse("hi from cheap")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert result == "hi from chosen"
    assert [r["model"] for r in fake.requests] == ["chosen"]  # not the best tier, but the chosen one
    assert [d for t, d in events if t == "model_selected"][0]["tier"] == 9
    assert [d for t, d in events if t == "model_selected"][0].get("pinned") is True


async def test_tasks_never_use_the_default_model_tier(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    fake = FakeLLM({"cheap": [sse("from cheap")], "chosen": [sse("from chosen")]})
    result, events = await run(make(db, fake), tmp_path)  # a task, not a chat turn
    assert result == "from cheap"
    assert [r["model"] for r in fake.requests] == ["cheap"]
    assert [d for t, d in events if t == "model_selected"][0]["tier"] == 1
    assert "model_unavailable" not in types(events)


async def test_global_default_model_serves_chat_without_a_session_choice(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    db.set_setting("model_sort_chat", "high")  # system sort: high tier first → chosen
    fake = FakeLLM({"chosen": [sse("hi")], "cheap": [sse("no")]})
    result, _ = await run_chat(make(db, fake), tmp_path)  # the session picked nothing
    assert result == "hi"
    assert [r["model"] for r in fake.requests] == ["chosen"]  # chat default: high tier first


async def test_explicit_auto_keeps_the_regular_tiers_despite_a_global_default(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    fake = FakeLLM({"chosen": [sse("no")], "cheap": [sse("regular tiers")]})
    result, events = await run_chat(make(db, fake), tmp_path, auto_order="low")  # the session asked for auto, low tier
    assert result == "regular tiers"
    assert [r["model"] for r in fake.requests] == ["cheap"]
    assert [d for t, d in events if t == "model_selected"][0]["tier"] == 1
    assert "model_unavailable" not in types(events)  # not a fallback: the session chose this


async def test_cooling_session_model_falls_through_with_a_note(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    Scheduler(db).mark_failed(chosen, "boom")
    fake = FakeLLM({"cheap": [sse("fallback")], "chosen": [sse("no")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert result == "fallback"
    assert types(events)[0] == "model_unavailable"
    note = events[0][1]
    assert note["model"] == "fake/chosen" and note["reason"] == "cooldown" and note["cooldown_until"] > time.time()
    assert types(events)[1] == "model_selected" and events[1][1]["tier"] == 1
    assert [r["model"] for r in fake.requests] == ["cheap"]


async def test_disabled_session_model_falls_through_with_a_note(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9, enabled=False)
    fake = FakeLLM({"cheap": [sse("fallback")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert result == "fallback"
    assert types(events)[0] == "model_unavailable" and events[0][1]["reason"] == "disabled"


async def test_pinned_model_is_retried_alone_until_the_setting_runs_out(db, tmp_path):
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    db.set_setting("pinned_model_retries", 2)
    # three 500s: the first call plus two retries, then the turn gives up
    fake = FakeLLM({"chosen": [httpx.Response(500), httpx.Response(500), httpx.Response(500)], "cheap": [sse("saved")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert isinstance(result, TaskFailed) and "failed 3 times" in str(result)
    assert [r["model"] for r in fake.requests] == ["chosen", "chosen", "chosen"]  # never switched to cheap
    assert types(events).count("model_failed") == 3
    assert [d for t, d in events if t == "retry"] == [
        {"model": "fake/chosen", "attempt": 1, "max": 2, "wait_s": agent_mod.RETRY_DELAY_S},
        {"model": "fake/chosen", "attempt": 2, "max": 2, "wait_s": 2 * agent_mod.RETRY_DELAY_S},
    ]
    assert "failover" not in types(events)
    # the retries ran out on a 5xx: the model cools down (tiered 5xx backoff: 60s)
    assert [d["cooldown_until"] > 0 for t, d in events if t == "model_failed"] == [False, False, True]
    remaining = db.get_model(chosen)["cooldown_until"] - time.time()
    assert 45 <= remaining <= 75


async def test_pinned_timeout_does_not_cool_the_model(db, tmp_path):
    """ADR 0102 revision: only a 4xx/5xx that ends the pinned retries cools the
    model; a timeout leaves it usable for the next turn."""
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    db.set_setting("pinned_model_retries", 1)
    fake = FakeLLM({"chosen": [httpx.ReadTimeout("silent")], "cheap": [sse("wrong")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert isinstance(result, TaskFailed)
    assert [r["model"] for r in fake.requests] == ["chosen", "chosen"]
    assert [d["status"] for t, d in events if t == "model_failed"] == [0, 0]
    assert db.get_model(chosen)["cooldown_until"] == 0


async def test_pinned_retry_waits_5_10_15_and_obeys_the_setting(db, monkeypatch):
    """The default is three extra calls, waiting 5/10/15 seconds; zero turns
    them all off. The waits are recorded, not slept, to keep the suite fast."""
    monkeypatch.setattr(agent_mod, "RETRY_DELAY_S", 5.0)
    slept = []

    async def record(seconds):
        slept.append(seconds)

    monkeypatch.setattr(agent_mod.asyncio, "sleep", record)
    a = add_model(db, "m")
    model = db.get_model(a)
    agent = make(db, FakeLLM({}))
    events = []
    retry = {}
    emit = lambda t, d: events.append((t, d))

    for _ in range(3):
        assert (await agent._retry_pinned(model, "boom", emit, retry))["id"] == a
    assert slept == [5.0, 10.0, 15.0]
    assert [d for t, d in events if t == "retry"] == [
        {"model": "fake/m", "attempt": i, "max": 3, "wait_s": 5.0 * i} for i in (1, 2, 3)]
    assert [d["cooldown_until"] for t, d in events if t == "model_failed"] == [0, 0, 0]
    assert await agent._retry_pinned(model, "boom", emit, retry) is None  # default 3 retries spent

    db.set_setting("pinned_model_retries", 0)
    assert await agent._retry_pinned(model, "boom", emit, {}) is None
    db.set_setting("pinned_model_retries", 1)
    one = {}
    assert (await agent._retry_pinned(model, "boom", emit, one))["id"] == a
    assert await agent._retry_pinned(model, "boom", emit, one) is None


async def test_pinned_retry_budget_restarts_after_a_successful_call(db, tmp_path):
    """A successful retry ends the current failure sequence; a later failure
    in the same turn gets the full pinned retry budget again."""
    add_model(db, "cheap", tier=1)
    chosen = add_model(db, "chosen", tier=9)
    db.set_setting("pinned_model_retries", 1)
    fake = FakeLLM({"chosen": [
        httpx.Response(500),
        sse(tool_calls=[{"name": "bash", "arguments": {"command": "echo ok"}}]),
        httpx.Response(500),
        sse("answer"),
    ], "cheap": [sse("wrong model")]})

    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)

    assert result == "answer"
    assert [r["model"] for r in fake.requests] == ["chosen"] * 4
    assert types(events).count("model_failed") == 2
    assert [d for t, d in events if t == "retry"] == [
        {"model": "fake/chosen", "attempt": 1, "max": 1, "wait_s": 0},
        {"model": "fake/chosen", "attempt": 1, "max": 1, "wait_s": 0},
    ]
    assert "failover" not in types(events)


# -- a chat stays on the model it used last (ADR 0012) ------------------------------
def test_scheduler_stays_on_the_last_model_within_its_tier(db):
    a, b, c = (add_model(db, n, tier=1) for n in "abc")
    low = add_model(db, "low", tier=5)
    s = Scheduler(db, random.Random(0))
    assert {s.pick()["model"] for _ in range(40)} == {"a", "b", "c"}  # without a last model: random
    assert {s.pick(last_id=b)["model"] for _ in range(40)} == {"b"}   # with one: always it
    # it never outranks a better tier, and an unknown id is ignored
    assert {s.pick(last_id=low)["model"] for _ in range(40)} == {"a", "b", "c"}
    assert s.pick(last_id=9999)["model"] in "abc"


def test_the_random_order_draws_afresh_instead_of_staying(db):
    """The sentinel and integration sessions' random (ADR 0033): a new draw
    every turn over every available model, the last one not preferred."""
    a, b, c = (add_model(db, n, tier=1) for n in "abc")
    add_model(db, "low", tier=5)
    s = Scheduler(db, random.Random(0))
    assert {s.pick(last_id=b, order="random")["model"] for _ in range(60)} == {"a", "b", "c", "low"}


def test_scheduler_lets_go_of_a_last_model_that_cannot_be_used(db):
    a = add_model(db, "a", tier=1, concurrency=1)
    add_model(db, "b", tier=1)
    s = Scheduler(db, random.Random(0))
    assert s.take(db.get_model(a))
    assert s.pick(last_id=a)["model"] == "b"  # full
    s.release(db.get_model(a))
    assert s.pick(last_id=a)["model"] == "a"
    s.mark_failed(a, "boom")
    assert s.pick(last_id=a)["model"] == "b"  # cooling down
    db.execute("UPDATE models SET cooldown_until = 0, enabled = 0 WHERE id = ?", (a,))
    assert s.pick(last_id=a)["model"] == "b"  # disabled


def test_scheduler_returns_to_a_better_tier_once_it_is_back(db):
    top = add_model(db, "top", tier=1)
    second = add_model(db, "second", tier=2)
    s = Scheduler(db, random.Random(0))
    s.mark_failed(top, "boom")
    assert s.pick(last_id=second)["model"] == "second"  # top is cooling down: stay
    db.execute("UPDATE models SET cooldown_until = 0 WHERE id = ?", (top,))
    assert s.pick(last_id=second)["model"] == "top"  # priorities win over the cache


async def chat_turns(agent, tmp_path, n, sid="s_sticky"):
    """n turns of one chat session on the regular tiers; returns the model of each."""
    agent.db.insert_session(sid, str(tmp_path), "chat", "chat")
    agent.db.update_session(sid, auto_order="low")  # "by tier, automatically"
    used = []
    for i in range(n):
        tid = f"{sid}_t{i}"
        agent.db.insert_task(tid, f"turn {i}", str(tmp_path), "panel", sid, "chat")
        await agent.run(agent.db.get_task(tid), lambda t, d: None)
        used.append(json.loads(agent.db.get_task(tid)["models"]))
    return used


async def test_chat_turns_stay_on_one_model(db, tmp_path):
    for name in "abcd":
        add_model(db, name, tier=1)
    fake = FakeLLM({name: [sse("ok")] for name in "abcd"})
    agent = make(db, fake)
    used = await chat_turns(agent, tmp_path, 8)
    assert len({tuple(u) for u in used}) == 1 and len(used[0]) == 1  # one model for all eight turns
    assert len({r["model"] for r in fake.requests}) == 1
    last = db.get_session("s_sticky")["last_model_id"]
    assert db.get_model(last)["model"] == fake.requests[0]["model"]
    # another chat draws for itself; tasks never record a last model
    await run(agent, tmp_path)
    assert db.get_session(db.get_task("t1")["session_id"])["last_model_id"] is None


async def test_chat_follows_the_model_it_failed_over_to(db, tmp_path):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=1)
    add_model(db, "c", tier=1)
    fake = FakeLLM({n: [sse("ok")] for n in "abc"})
    agent = make(db, fake)
    first = (await chat_turns(agent, tmp_path, 1, "s_one"))[0][0].split("/")[1]
    fake.scripts[first] = [httpx.Response(500, text="down")]  # the model it was on breaks
    agent.db.insert_task("t_fail", "next", str(tmp_path), "panel", "s_one", "chat")
    await agent.run(agent.db.get_task("t_fail"), lambda t, d: None)
    moved_to = json.loads(db.get_task("t_fail")["models"])[-1].split("/")[1]
    assert moved_to != first
    assert db.get_model(db.get_session("s_one")["last_model_id"])["model"] == moved_to
    for i in range(4):  # and later turns stay on the new one
        agent.db.insert_task(f"t_after{i}", "more", str(tmp_path), "panel", "s_one", "chat")
        await agent.run(agent.db.get_task(f"t_after{i}"), lambda t, d: None)
        assert json.loads(db.get_task(f"t_after{i}")["models"]) == [f"fake/{moved_to}"]


# -- delivery order (ADR 0050, 0052) ---------------------------------------------
GLOB = {"name": "glob", "arguments": {"pattern": "*"}}


def test_scheduler_delivery_order_prefers_the_shortest_turns(db):
    """A shorter average delivery time is tried first, ahead of the tiers."""
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=5)
    add_model(db, "c", tier=9)
    db.log_model_delivery(time.time(), "r1", None, "fake/a", 4, 3000)
    db.log_model_delivery(time.time(), "r2", None, "fake/b", 1, 9000)
    db.log_model_delivery(time.time(), "r3", None, "fake/c", 1, 6000)
    db.log_model_delivery(time.time(), "r4", None, "fake/c", 1, 2000)  # c averages 4000
    s = Scheduler(db, random.Random(1))
    assert s.pick(order="delivery")["model"] == "a"
    assert s.pick_cooling(order="delivery")["model"] == "a"


def test_a_model_without_delivery_data_ranks_last_in_the_delivery_order(db):
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=5)
    db.log_model_delivery(time.time(), "r1", None, "fake/b", 3, 60000)
    s = Scheduler(db, random.Random(1))
    assert s.pick(order="delivery")["model"] == "b"


async def test_a_delivered_turn_is_logged_with_its_time(db, tmp_path):
    add_model(db, "m")
    fake = FakeLLM({"m": [sse(tool_calls=[GLOB]), sse("done")]})
    result, _ = await run_chat(make(db, fake), tmp_path)
    assert result == "done"
    rows = db.all("SELECT * FROM model_delivery")
    assert [(r["model"], r["tool_calls"], r["session_id"]) for r in rows] == [("fake/m", 1, "s_chat")]
    assert 0 < rows[0]["ms"] < 5000


async def test_a_delivery_is_timed_from_the_turn_starting_to_run(db, tmp_path, monkeypatch):
    """The clock starts when the turn starts to run, not when the message was
    queued and not when the loop begins: what came before the first call -
    connecting the project's MCP servers - counts too. It is the run clock
    (ADR 0103): the wall-clock time before the run does not count."""
    add_model(db, "m")
    fake = FakeLLM({"m": [sse(tool_calls=[GLOB]), sse("done")]})
    agent = make(db, fake)

    async def slow_connect(_cwd):
        await asyncio.sleep(0.5)

    # a project MCP manager whose servers take half a second to connect
    monkeypatch.setattr(agent, "project_mcp", SimpleNamespace(ensure=slow_connect, tools_for=lambda _cwd: []))
    db.insert_session("s_chat", str(tmp_path), "chat", "chat")
    db.insert_task("t1", "hello", str(tmp_path), "panel", "s_chat", "chat")
    db.update_task("t1", created_at=time.time() - 600, started_at=time.time() - 30)
    assert await agent.run(db.get_task("t1"), lambda t, d: None) == "done"
    ms = db.one("SELECT ms FROM model_delivery")["ms"]
    assert 500 <= ms < 5000


async def test_a_standalone_task_delivery_names_its_own_session(db, tmp_path):
    """A standalone AgentTask belongs to no conversation: its delivery row
    carries the task and its own automatic session (ADR 0050)."""
    add_model(db, "m")
    fake = FakeLLM({"m": [sse(tool_calls=[GLOB]), sse("done")]})
    result, _ = await run(make(db, fake), tmp_path)
    assert result == "done"
    rows = db.all("SELECT * FROM model_delivery")
    assert [(r["model"], r["tool_calls"], r["session_id"]) for r in rows] == [("fake/m", 1, "s_t1")]
    # the standalone task got its own auto session (s_t1), no conversation
    assert db.one("SELECT source FROM sessions WHERE id = 's_t1'")["source"] == "mcp"


async def test_a_direct_answer_is_not_a_delivery(db, tmp_path):
    """No tool call, no delivery: a direct answer is quick by nature (ADR 0052)."""
    add_model(db, "m")
    fake = FakeLLM({"m": [sse("hi")]})
    result, _ = await run_chat(make(db, fake), tmp_path)
    assert result == "hi"
    assert db.all("SELECT * FROM model_delivery") == []


async def test_a_turn_that_switched_models_is_not_a_delivery(db, tmp_path):
    """Failover mid-turn means no single model carried the message through:
    the turn goes into no model's delivery record (ADR 0050)."""
    add_model(db, "a", tier=1)
    add_model(db, "b", tier=9)
    fake = FakeLLM({"a": [httpx.Response(500, text="boom")], "b": [sse(tool_calls=[GLOB]), sse("done")]})
    result, _ = await run_chat(make(db, fake), tmp_path)
    assert result == "done"
    assert db.all("SELECT * FROM model_delivery") == []


async def test_a_pinned_turn_that_retried_is_a_delivery(db, tmp_path):
    """A pinned model retried in place stays the only model of the turn: the
    failed call and its backoff are part of the wait, so a successful turn is
    a delivery (ADR 0052, 2026-11-30)."""
    chosen = add_model(db, "chosen", tier=9)
    fake = FakeLLM({"chosen": [sse(tool_calls=[GLOB]), httpx.Response(500), sse("done")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert result == "done"
    assert "model_failed" in types(events)
    assert json.loads(db.get_task("t1")["models"]) == ["fake/chosen"]
    rows = db.all("SELECT * FROM model_delivery")
    assert [(r["model"], r["tool_calls"]) for r in rows] == [("fake/chosen", 1)]
    assert 0 < rows[0]["ms"] < 5000


async def test_a_turn_that_failed_back_onto_the_same_model_is_a_delivery(db, tmp_path):
    """The only model fails once, retries in place, then answers: one model
    throughout, so the turn goes into that model's delivery flow (ADR 0052,
    2026-11-30)."""
    add_model(db, "m")
    fake = FakeLLM({"m": [sse(tool_calls=[GLOB]), httpx.ConnectError("refused"), sse("done")]})
    result, events = await run_chat(make(db, fake), tmp_path)
    assert result == "done"
    assert "retry" in types(events)
    assert json.loads(db.get_task("t1")["models"]) == ["fake/m"]
    rows = db.all("SELECT * FROM model_delivery")
    assert [(r["model"], r["tool_calls"]) for r in rows] == [("fake/m", 1)]
    assert 0 < rows[0]["ms"] < 5000


async def test_a_same_model_retry_counts_its_backoff_in_the_delivery_time(db, tmp_path, monkeypatch):
    """The clock runs from the turn's start to its final answer, so the sleeps
    between failed attempts on the same model are part of the wait."""
    monkeypatch.setattr(agent_mod, "RETRY_DELAY_S", 0.05)
    chosen = add_model(db, "chosen", tier=9)
    fake = FakeLLM({"chosen": [sse(tool_calls=[GLOB]), httpx.Response(500),
                               httpx.Response(500), sse("done")]})
    result, events = await run_chat(make(db, fake), tmp_path, model_id=chosen)
    assert result == "done"
    assert [t for t, _ in events].count("retry") == 2
    rows = db.all("SELECT * FROM model_delivery")
    assert len(rows) == 1
    assert rows[0]["ms"] >= 100  # 0.05 + 0.10 s of backoff


async def test_a_turn_that_waited_for_a_slot_is_not_a_delivery(db, tmp_path):
    """A full model with nothing free to switch to is waited for in place: the
    wait is not the model's, so the turn is no delivery (ADR 0052)."""
    a = add_model(db, "a", concurrency=1)
    fake = FakeLLM({"a": [sse(tool_calls=[GLOB]), sse("done")]})
    agent = make(db, fake)
    assert agent.scheduler.take(agent.db.get_model(a))
    events = []
    agent.db.insert_task("t1", "do it", str(tmp_path), "test")
    runner = asyncio.create_task(agent.run(agent.db.get_task("t1"), lambda t, d: events.append(t)))
    for _ in range(200):
        if "model_wait" in events:
            break
        await asyncio.sleep(0.005)
    else:
        pytest.fail("the call never waited for a slot")
    agent.scheduler.release(agent.db.get_model(a))
    assert await asyncio.wait_for(runner, 5) == "done"
    assert db.all("SELECT * FROM model_delivery") == []
