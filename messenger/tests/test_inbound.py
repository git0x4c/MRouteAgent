"""文件说明：入站：消息与指令怎么变成接入接口的调用和直接回复。
时间：2026-11-23
"""
import asyncio

from fakes import FakeChannel, FakeMRouteAgent
from mrouteagent_messenger.channel import Incoming
from mrouteagent_messenger.inbound import Inbound, parse_command
from mrouteagent_messenger.mrouteagent import MRouteAgentError
from mrouteagent_messenger.render import EMPTY_TEXT, HELP_TEXT, QUEUED_TEXT, UNSUPPORTED_TEXT


def msg(text="你好", conversation="group-cid1", message_id="m1", quoted=None) -> Incoming:
    return Incoming(conversation=conversation, conversation_name="测试群", kind="group", sender_id="s1",
                    sender_name="张三", message_id=message_id, text=text, quoted=quoted,
                    extra={"via": "test", "to": conversation})


def setup():
    nl, ch = FakeMRouteAgent(), FakeChannel()
    return nl, ch, Inbound(nl, ch)


def test_parse_command():
    assert parse_command("/new") == ("new", "")
    assert parse_command(" /Compact 保留结论 ") == ("compact", "保留结论")
    assert parse_command("/review 这个") is None
    assert parse_command("hi") is None


async def test_a_message_goes_to_mrouteagent_and_is_marked_received():
    nl, ch, inbound = setup()
    await inbound.handle(msg(" 你好 ", quoted="上一条"))
    ((name, body),) = nl.calls
    assert name == "send"
    assert body == {"source_name": "钉钉", "conversation": "group-cid1", "conversation_name": "测试群",
                    "kind": "group", "sender": {"id": "s1", "name": "张三"}, "message_id": "m1",
                    "text": "（引用了一条消息）\n> 上一条\n\n你好", "extra": {"via": "test", "to": "group-cid1"}}
    assert ch.marks == [("received", "group-cid1")] and ch.sent == []


async def test_queued_and_duplicate():
    nl, ch, inbound = setup()
    nl.results["send"] = {"task_id": "rcpt_2", "duplicate": False, "waiting": True}
    await inbound.handle(msg())
    assert [s["text"] for s in ch.sent] == [QUEUED_TEXT] and ch.marks == [("received", "group-cid1")]
    assert ch.sent_flags == [(False, True)]
    nl.results["send"] = {"task_id": "rcpt_2", "duplicate": True, "waiting": True}
    await inbound.handle(msg())
    assert len(ch.sent) == 1 and len(ch.marks) == 1


async def test_errors_and_unsupported_get_a_reply():
    nl, ch, inbound = setup()
    nl.errors["send"] = MRouteAgentError("x", 404)
    await inbound.handle(msg())
    await inbound.handle(msg(text=None))
    await inbound.handle(msg(text="  "))
    assert [s["text"] for s in ch.sent] == ["⚠️ mrouteagent 没有打开「接入」，请联系管理员", UNSUPPORTED_TEXT, EMPTY_TEXT]
    assert ch.marks == []


async def test_commands():
    nl, ch, inbound = setup()
    nl.results["stop"] = {"cancelled": 2}
    nl.results["status"] = {"session_id": "s_1", "title": "测试群", "turns": 1}
    for text in ("/help", "/new", "/stop", "/status", "/compact 保留结论"):
        await inbound.handle(msg(text))
    texts = [s["text"] for s in ch.sent]
    assert texts[0] == HELP_TEXT and texts[1].startswith("🆕") and texts[2] == "⏹ 已中断（取消了 2 条）"
    assert texts[3].startswith("**会话** 测试群")
    assert len(texts) == 4  # 压缩没在排队：结果等 turn_finished 再回
    assert [c[0] for c in nl.calls] == ["new", "stop", "status", "compact"]
    assert nl.calls[-1][1] == ("group-cid1", "保留结论", {"via": "test", "to": "group-cid1"}, "m1")
    assert ch.marks == [("received", "group-cid1")]
    nl.results["compact"] = {"waiting": True}
    nl.errors["status"] = MRouteAgentError("x", None)
    await inbound.handle(msg("/compact"))
    await inbound.handle(msg("/status"))
    assert [s["text"] for s in ch.sent][-2:] == ["⏳ 压缩已排队，当前这一轮结束后开始", "⚠️ mrouteagent 暂时连不上，请稍后再试"]


async def test_unknown_slash_goes_to_the_model():
    nl, ch, inbound = setup()
    await inbound.handle(msg("/review 看看"))
    assert nl.calls[0][0] == "send" and nl.calls[0][1]["text"] == "/review 看看"


async def test_one_conversation_is_handed_in_order():
    nl, ch, inbound = setup()
    nl.delay = 0.05
    await asyncio.gather(inbound.handle(msg("一", message_id="a")), inbound.handle(msg("二", message_id="b")),
                         inbound.handle(msg("三", conversation="dm-s2", message_id="c")))
    sends = [body["text"] for name, body in nl.calls]
    assert sends.index("一") < sends.index("二")
