"""文件说明：事件流：结果怎么发回去、进度与「处理中」、编号落盘与去重、只认自己的附加字段。
时间：2026-11-23
"""
import asyncio
from datetime import date

from fakes import FakeChannel, FakeMRouteAgent
from mrouteagent_messenger.events import PROGRESS_AFTER, EventPump
from mrouteagent_messenger.mrouteagent import MRouteAgentError
from mrouteagent_messenger.render import PROGRESS_TEXT
from mrouteagent_messenger.state import DailyProgressStore, LastEventStore

EXTRA = {"via": "test", "to": "group-cid1"}


def ev(id_, type_, trigger="message", extra=EXTRA, task="rcpt_1", conversation="group-cid1", **data):
    return {"id": id_, "type": type_, "task_id": task, "conversation": conversation,
            "data": {"mode": "chat", "trigger": trigger, "message_id": "m1", "extra": extra, **data}}


def pump(tmp_path, *, daily=None, **kw):
    nl, ch = FakeMRouteAgent(), FakeChannel()
    store = LastEventStore(tmp_path / "last_event_id.dingtalk")
    daily = daily or DailyProgressStore(tmp_path / "progress_sent.dingtalk.json")
    kw.setdefault("progress_after", 60)
    return nl, ch, store, EventPump(nl, ch, store, daily, **kw)


async def test_a_finished_turn_is_sent_with_a_mention_and_marked(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    await p.process(ev(1, "turn_started"))
    await p.process(ev(2, "turn_finished", status="succeeded", result="答案"))
    assert ch.sent == [{"to": "group-cid1", "text": "答案", "mention": True, "retry": True}]
    assert ch.marks == [("finished", "group-cid1", "succeeded")]
    assert store.value == 2 and LastEventStore(tmp_path / "last_event_id.dingtalk").value == 2


async def test_scheduled_turns_and_compaction_do_not_mention(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    await p.process(ev(1, "turn_finished", trigger="schedule", status="succeeded", result="日报"))
    await p.process(ev(2, "turn_finished", status="succeeded", mode="compact"))
    assert [(s["text"][:2], s["mention"]) for s in ch.sent] == [("日报", False), ("🗜️", False)]
    assert ch.marks == [("finished", "group-cid1", "succeeded")]  # 定时任务那一轮不动表情


async def test_long_results_mention_only_in_the_first_part(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    await p.process(ev(1, "turn_finished", status="succeeded", result="x" * 13000))
    assert [s["mention"] for s in ch.sent] == [True, False, False]


async def test_a_result_that_cannot_be_sent_is_marked_failed(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    ch.fail = True
    await p.process(ev(1, "turn_finished", status="succeeded", result="答案"))
    assert ch.marks == [("finished", "group-cid1", "failed")] and store.value == 1


async def test_events_of_other_programs_are_skipped(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    await p.process(ev(5, "turn_finished", extra={"reply_token": "rt"}, status="succeeded", result="x"))
    await p.process(ev(6, "turn_finished", extra=None, status="succeeded", result="x"))
    assert ch.sent == [] and ch.marks == [] and store.value == 6


async def test_replayed_events_are_handled_once(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    await p.process(ev(3, "turn_finished", status="succeeded", result="a"))
    await p.process(ev(3, "turn_finished", status="succeeded", result="a"))
    await p.process(ev(2, "turn_finished", status="succeeded", result="b"))
    assert [s["text"] for s in ch.sent] == ["a"]


async def test_progress_is_throttled(tmp_path):
    nl, ch, store, p = pump(tmp_path, progress_interval=60)
    await p.process(ev(1, "turn_started"))
    await p.process(ev(2, "progress", rounds=1, tool_calls=2))
    await p.process(ev(3, "progress", rounds=2, tool_calls=3))
    await p.process(ev(4, "progress", trigger="schedule", task="rcpt_9", rounds=1, tool_calls=1))
    assert ch.marks == [("progress", "group-cid1", 1, 2)]
    await p.process(ev(5, "turn_finished", status="cancelled"))
    await p.process(ev(6, "progress", rounds=9, tool_calls=9))  # 晚到的进度
    assert ch.marks[-1] == ("finished", "group-cid1", "cancelled")


async def test_progress_text_after_a_while_only_once_and_before_the_result(tmp_path):
    nl, ch, store, p = pump(tmp_path, progress_after=0.05)
    await p.process(ev(1, "turn_started"))
    await asyncio.sleep(0.15)
    await p.process(ev(2, "turn_finished", status="succeeded", result="答案"))
    assert [(s["text"], s["retry"], s["mention"]) for s in ch.sent] == [(PROGRESS_TEXT, False, False),
                                                                         ("答案", True, True)]
    # 很快结束的一轮不发「处理中」
    await p.process(ev(3, "turn_started", task="rcpt_2", conversation="group-other"))
    await p.process(ev(4, "turn_finished", task="rcpt_2", status="succeeded", result="快"))
    await asyncio.sleep(0.1)
    assert [s["text"] for s in ch.sent][2:] == ["快"]


async def test_progress_text_is_once_per_conversation_per_day(tmp_path):
    nl, ch, store, p = pump(tmp_path, progress_after=0.05)
    await p.process(ev(1, "turn_started"))
    await asyncio.sleep(0.15)
    await p.process(ev(2, "turn_finished", status="succeeded", result="答案"))
    await p.process(ev(3, "turn_started", task="rcpt_2"))
    await asyncio.sleep(0.1)
    await p.process(ev(4, "turn_finished", task="rcpt_2", status="succeeded", result="快"))
    await p.process(ev(5, "turn_started", task="rcpt_3", conversation="group-other"))
    await asyncio.sleep(0.1)
    await p.process(ev(6, "turn_finished", task="rcpt_3", status="succeeded", result="别群"))
    assert [s["text"] for s in ch.sent] == [PROGRESS_TEXT, "答案", "快", PROGRESS_TEXT, "别群"]


async def test_progress_text_after_restart_and_the_next_day(tmp_path):
    today = [date(2026, 11, 23)]
    path = tmp_path / "progress_sent.dingtalk.json"
    daily = DailyProgressStore(path, today=lambda: today[0])
    assert daily.claim("group-cid1") is True and daily.claim("group-cid1") is False
    assert DailyProgressStore(path, today=lambda: today[0]).claim("group-cid1") is False  # 重启后仍记得

    nl, ch, store, p = pump(tmp_path, daily=daily, progress_after=0.05)
    await p.process(ev(1, "turn_started"))
    await asyncio.sleep(0.1)
    assert ch.sent == []  # 当天这个会话已经发过
    await p.process(ev(2, "turn_finished", status="succeeded", result="一"))
    today[0] = date(2026, 11, 24)
    await p.process(ev(3, "turn_started", task="rcpt_2"))
    await asyncio.sleep(0.1)
    await p.process(ev(4, "turn_finished", task="rcpt_2", status="succeeded", result="二"))
    assert [s["text"] for s in ch.sent] == ["一", PROGRESS_TEXT, "二"]


async def test_failed_progress_text_does_not_use_the_day_quota(tmp_path):
    nl, ch, store, p = pump(tmp_path, progress_after=0.05)
    ch.fail = True
    await p.process(ev(1, "turn_started"))
    await asyncio.sleep(0.15)
    assert ch.sent == []
    ch.fail = False
    await p.process(ev(2, "turn_finished", status="succeeded", result="答案"))
    await p.process(ev(3, "turn_started", task="rcpt_2"))
    await asyncio.sleep(0.1)
    assert [s["text"] for s in ch.sent] == ["答案", PROGRESS_TEXT]


def test_progress_timer_is_one_minute():
    assert PROGRESS_AFTER == 60.0


async def test_run_takes_only_new_events_first_and_resumes_from_the_last(tmp_path):
    nl, ch, store, p = pump(tmp_path, reconnect_delays=(0.01,))
    nl.streams = [
        [{"type": "ready", "after": 10}, ev(11, "turn_finished", status="succeeded", result="一")],
        MRouteAgentError("断了", None),
        [{"type": "ready", "after": 11}, ev(12, "turn_finished", status="succeeded", result="二")],
    ]
    task = asyncio.create_task(p.run())
    for _ in range(100):
        if store.value >= 12:
            break
        await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert nl.connected_after[:3] == [-1, 11, 11]
    assert [s["text"] for s in ch.sent] == ["一", "二"] and store.value == 12


async def test_a_notice_from_the_assistant_is_sent_without_mention_or_retry(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    await p.process(ev(1, "notice", trigger="assistant", text="巡检完成，一切正常"))
    assert ch.sent == [{"to": "group-cid1", "text": "巡检完成，一切正常", "mention": False, "retry": False}]
    assert ch.marks == [] and store.value == 1  # 不占「处理中」，不动表情


async def test_a_notice_that_cannot_be_sent_is_dropped_not_retried(tmp_path):
    nl, ch, store, p = pump(tmp_path)
    ch.fail = True
    await p.process(ev(1, "notice", trigger="assistant", text="巡检完成"))
    assert ch.sent == [] and ch.marks == [] and store.value == 1  # 编号照常落盘，不重试


async def test_proactive_interim_flags_and_channel_capabilities(tmp_path):
    from mrouteagent_messenger.channel import ChannelCapabilities

    nl, ch, store, p = pump(tmp_path, progress_after=0.05)
    ch.capabilities = ChannelCapabilities(max_length=200, length_unit="utf8_bytes", max_parts=3)
    await p.process(ev(1, "turn_started"))
    await asyncio.sleep(0.1)
    await p.process(ev(2, "turn_finished", status="succeeded", result="中" * 90))
    await p.process(ev(3, "turn_finished", trigger="schedule", status="succeeded", result="日报"))
    await p.process(ev(4, "notice", trigger="assistant", text="告警"))
    assert ch.sent_flags == [
        (False, True),
        (False, False),
        (True, False),
        (True, False),
        (True, False),
    ]
    assert all(len(s["text"].encode("utf-8")) <= 200 for s in ch.sent)
