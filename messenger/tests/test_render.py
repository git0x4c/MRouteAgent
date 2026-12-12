"""文件说明：发回聊天的文字：拆分、结果、状态、引用拼接。
时间：2026-11-23
"""
from mrouteagent_messenger.render import (TRUNCATED_NOTE, compose_text, finished_text, split_reply, status_text)


def test_short_reply_is_one_part():
    assert split_reply("hi") == ["hi"]


def test_long_reply_splits_at_newlines_and_numbers_the_parts():
    text = ("x" * 50 + "\n") * 300  # 约 15300 字
    parts = split_reply(text, limit=6000)
    assert len(parts) == 3
    assert all(len(p) <= 6000 for p in parts)
    assert parts[0].endswith("（1/3）") and parts[1].endswith("（2/3）")


def test_too_long_reply_is_truncated_with_a_note():
    parts = split_reply("y" * 30000, limit=6000, max_parts=3)
    assert len(parts) == 3 and TRUNCATED_NOTE in parts[-1]


def test_finished_texts():
    assert finished_text("chat", "succeeded", " 好 ", None) == "好"
    assert finished_text("chat", "succeeded", "", None) == "（这一轮没有回复内容）"
    assert finished_text("chat", "failed", None, "模型\n挂了") == "❌ 这一轮失败：模型 挂了"
    over = finished_text("chat", "over_limit", "已查到 A", "Reached the limit of 3 steps.")
    assert over.startswith("⚠️ 这一轮超限（Reached the limit of 3 steps.）") and over.endswith("已查到 A")
    assert finished_text("chat", "over_limit", None, "x").startswith("❌ 这一轮超限了，没有结论")
    assert finished_text("chat", "timeout", None, None).startswith("❌ 这一轮超限了")  # mrouteagent before ADR 0103
    assert finished_text("chat", "cancelled", None, None) == "⏹ 已中断"
    assert finished_text("compact", "succeeded", None, None).startswith("🗜️")
    assert finished_text("compact", "failed", None, "x") == "❌ 压缩失败：x"


def test_status_text():
    assert status_text({"session_id": None}) == "当前没有会话，发一条消息就会新建"
    text = status_text({"session_id": "s_1", "title": "群", "turns": 3, "cwd": "/d", "model": "m",
                        "context": {"tokens": 50, "window": 100},
                        "running": {"mode": "chat", "rounds": 2, "tool_calls": 4, "started_at": 100.0},
                        "queued": 1, "last": {"status": "succeeded"}}, now=165.0)
    assert "**会话** 群（共 3 轮）" in text and "50 / 100（50%）" in text
    assert "第 2 步，调了 4 次工具，已跑 1 分 5 秒" in text and "排队：1 条" in text and "最近一轮：成功" in text


def test_compose_text_with_quotes():
    assert compose_text(" hi ", None) == "hi"
    assert compose_text("看看", "第一行\n第二行") == "（引用了一条消息）\n> 第一行\n> 第二行\n\n看看"
    assert compose_text("", "").startswith("（引用了一条非文字消息")


def test_split_reply_by_utf8_bytes_for_cjk_and_emoji():
    line = "中" * 30 + "🚀" * 5 + "\n"
    parts = split_reply(line * 40, limit=1800, max_parts=3, unit="utf8_bytes")
    assert len(parts) == 3
    assert all(len(p.encode("utf-8")) <= 1800 for p in parts)
    assert parts[0].endswith("（1/3）") and parts[1].endswith("（2/3）")
    assert TRUNCATED_NOTE not in parts[-1]

    huge = ("汉" * 100 + "\n") * 100
    parts2 = split_reply(huge, limit=2000, max_parts=3, unit="utf8_bytes")
    assert len(parts2) == 3
    assert TRUNCATED_NOTE in parts2[-1]
    assert all(len(p.encode("utf-8")) <= 2000 for p in parts2)
