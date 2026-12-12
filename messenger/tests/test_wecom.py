from __future__ import annotations

import asyncio
import json
import socket

import httpx
import pytest
import websockets

from fakes import FakeDingTalk
from mrouteagent_messenger import config, runner
from mrouteagent_messenger.channel import SendFailed
from mrouteagent_messenger.common import VIA
from mrouteagent_messenger.config import DingTalkConfig, WeComConfig
from mrouteagent_messenger.dingtalk.channel import DingTalkChannel
from mrouteagent_messenger.wecom.channel import THINKING_TEXT, WeComChannel
from mrouteagent_messenger.wecom.message import parse_frame, strip_leading_mention
from mrouteagent_messenger.wecom.ws import (
    CMD_EVENT_CALLBACK,
    CMD_HEARTBEAT,
    CMD_MSG_CALLBACK,
    CMD_RESPOND,
    CMD_SEND,
    CMD_SUBSCRIBE,
    EVENT_DISCONNECTED,
    WeComAuthError,
    WeComDisconnectedError,
    WeComError,
    WeComWsClient,
    check_credentials,
)

NOW = 1_800_000_000.0


def msg_frame(*, req_id: str = "cb_1", msg_id: str = "m1", chattype: str = "group",
              chatid: str = "wrGroup1", userid: str = "zhangsan", msgtype: str = "text",
              content: str = "@助手 你好", quote: dict | None = None, **extra_body) -> dict:
    body: dict = {
        "msgid": msg_id,
        "aibotid": "bot_1",
        "chattype": chattype,
        "from": {"userid": userid},
        "msgtype": msgtype,
    }
    if chattype == "group" and chatid is not None:
        body["chatid"] = chatid
    if msgtype == "text":
        body["text"] = {"content": content}
    if quote is not None:
        body["quote"] = quote
    body.update(extra_body)
    return {"cmd": CMD_MSG_CALLBACK, "headers": {"req_id": req_id}, "body": body}


class FakeWeComWs:
    def __init__(self, *, connected: bool = True, conn_epoch: int = 1):
        self._connected = connected
        self._conn_epoch = conn_epoch
        self.pending: set[str] = set()
        self.streams: list[dict] = []
        self.proactive: list[dict] = []
        self.stream_errors: list[WeComError | None] = []
        self.proactive_errors: list[WeComError | None] = []
        self.closed = False

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def conn_epoch(self) -> int:
        return self._conn_epoch

    def has_pending_ack(self, req_id: str) -> bool:
        return req_id in self.pending

    async def run(self, on_message) -> None:
        await asyncio.Event().wait()

    async def reply_stream(self, req_id: str, stream_id: str, content: str, *, finish: bool) -> dict:
        if self.stream_errors:
            err = self.stream_errors.pop(0)
            if err is not None:
                raise err
        self.streams.append({"req_id": req_id, "stream_id": stream_id, "content": content, "finish": finish})
        return {"headers": {"req_id": req_id}, "errcode": 0, "errmsg": "ok"}

    async def send_markdown(self, chat_id: str, content: str) -> dict:
        if self.proactive_errors:
            err = self.proactive_errors.pop(0)
            if err is not None:
                raise err
        self.proactive.append({"chat_id": chat_id, "content": content})
        return {"headers": {"req_id": "send_1"}, "errcode": 0, "errmsg": "ok"}

    async def close(self) -> None:
        self.closed = True


def make_channel(*, ws: FakeWeComWs | None = None, clock=None, **over) -> tuple[FakeWeComWs, WeComChannel]:
    values = dict(
        source="wecom", source_name="企业微信", bot_id="bot_1", secret="sec_1",
        ws_url="wss://openws.work.weixin.qq.com", block_users=frozenset(), block_groups=frozenset(),
    )
    values.update(over)
    fake_ws = ws or FakeWeComWs()
    ch = WeComChannel(WeComConfig(**values), ws=fake_ws, retry_delays=(0, 0), clock=clock or (lambda: NOW))
    return fake_ws, ch


def test_parse_group_and_dm_messages():
    p = parse_frame(msg_frame(content="@助手\u2005/status"), received_ms=1000)
    assert p is not None
    m = p.incoming
    assert (m.conversation, m.kind, m.sender_id, m.sender_name, m.message_id, m.text, m.quoted) == (
        "group-wrGroup1", "group", "zhangsan", "zhangsan", "m1", "/status", None,
    )
    assert m.extra == {
        "via": VIA, "channel": "wecom", "chat_type": "group", "chat_id": "wrGroup1",
        "user_id": "zhangsan", "msg_id": "m1", "req_id": "cb_1", "received_at_ms": 1000,
    }

    dm = parse_frame(msg_frame(chattype="single", chatid=None, content="@foo bar"), received_ms=2000)
    assert dm is not None
    assert (dm.incoming.conversation, dm.incoming.kind, dm.incoming.text) == ("dm-zhangsan", "direct", "@foo bar")
    assert dm.incoming.extra["chat_id"] == "zhangsan" and dm.incoming.extra["chat_type"] == "dm"


def test_strip_leading_mention_edge_cases():
    assert strip_leading_mention("@机器人 你好") == "你好"
    assert strip_leading_mention("  @机器人\u2005/new") == "/new"
    assert strip_leading_mention("@机器人") == ""
    assert strip_leading_mention("@机器人 @李四 看看") == "@李四 看看"
    assert strip_leading_mention("hello@example.com") == "hello@example.com"


def test_parse_non_text_quotes_and_invalid_frames():
    assert parse_frame(msg_frame(msgtype="image"), received_ms=0).incoming.text is None
    assert parse_frame(msg_frame(msgtype="mixed"), received_ms=0).incoming.text is None
    assert parse_frame(msg_frame(msgtype="voice"), received_ms=0).incoming.text is None
    assert parse_frame(msg_frame(msgtype="file"), received_ms=0).incoming.text is None

    assert parse_frame(msg_frame(quote={"msgtype": "text", "text": {"content": "上文"}}), received_ms=0).incoming.quoted == "上文"
    assert parse_frame(msg_frame(quote={"msgtype": "voice", "voice": {"content": "语音转文字"}}), received_ms=0).incoming.quoted == "语音转文字"
    mixed_q = {"msgtype": "mixed", "mixed": {"msg_item": [
        {"msgtype": "text", "text": {"content": "甲"}},
        {"msgtype": "image", "image": {"url": "https://x"}},
        {"msgtype": "text", "text": {"content": "乙"}},
    ]}}
    assert parse_frame(msg_frame(quote=mixed_q), received_ms=0).incoming.quoted == "甲乙"
    assert parse_frame(msg_frame(quote={"msgtype": "image"}), received_ms=0).incoming.quoted == ""

    assert parse_frame({"cmd": CMD_EVENT_CALLBACK, "body": {}}, received_ms=0) is None
    assert parse_frame(msg_frame(msg_id=""), received_ms=0) is None
    assert parse_frame(msg_frame(userid=""), received_ms=0) is None
    assert parse_frame(msg_frame(chattype="group", chatid=""), received_ms=0) is None


async def test_filters_dedup_and_channel_ownership():
    ws, ch = make_channel(block_users=frozenset({"bad"}), block_groups=frozenset({"grpBad"}))
    got = []

    async def deliver(m):
        got.append(m.message_id)

    await ch.handle_frame(msg_frame(msg_id="a"), deliver)
    await ch.handle_frame(msg_frame(msg_id="a"), deliver)
    await ch.handle_frame(msg_frame(msg_id="b", userid="bad"), deliver)
    await ch.handle_frame(msg_frame(msg_id="c", chatid="grpBad"), deliver)
    await ch.handle_frame(msg_frame(msg_id="d", chattype="single", chatid=None), deliver)
    assert got == ["a", "d"]

    wecom_extra = {"via": VIA, "channel": "wecom", "chat_id": "x"}
    dt_extra = {"via": VIA, "chat_type": "group", "conversation_id": "cid"}
    assert ch.owns(wecom_extra) and not ch.owns(dt_extra) and not ch.owns({"via": "other"})

    dt = DingTalkChannel(DingTalkConfig(source="dt", source_name="钉钉", client_id="c", client_secret="s",
                                        block_users=frozenset(), block_groups=frozenset()))
    assert dt.owns(dt_extra) and not dt.owns(wecom_extra)
    await dt.close()
    await ch.close()


async def test_stream_lifecycle_progress_interim_and_multipart():
    ws, ch = make_channel()
    captured = []

    async def deliver(m):
        captured.append(m)

    await ch.handle_frame(msg_frame(req_id="cb_stream", msg_id="m1"), deliver)
    extra = captured[0].extra

    ch.received(extra)
    await ch.drain()
    ch.progress(extra, 2, 3)
    await ch.drain()
    ch.progress(extra, 2, 3)
    await ch.drain()
    await ch.send(extra, "⏳ 仍在处理中", interim=True, retry=False)
    await ch.send(extra, "第一段", proactive=False)
    await ch.send(extra, "第二段", proactive=True)
    ch.finished(extra, "succeeded")
    ch.progress(extra, 9, 9)
    await ch.drain()

    assert len(ws.streams) == 4
    assert len({s["stream_id"] for s in ws.streams}) == 1
    assert [(s["content"], s["finish"]) for s in ws.streams] == [
        (THINKING_TEXT, False),
        ("⏳ 思考中…（第 2 步 · 3 次工具）", False),
        ("⏳ 仍在处理中", False),
        ("第一段", True),
    ]
    assert ws.proactive == [{"chat_id": "wrGroup1", "content": "第二段"}]
    await ch.close()


async def test_received_does_not_overwrite_queued_interim():
    ws, ch = make_channel()
    captured = []
    await ch.handle_frame(msg_frame(req_id="cb_q", msg_id="m_q"), lambda m: asyncio.sleep(0, result=captured.append(m)))
    extra = captured[0].extra

    ch.received(extra)
    await ch.send(extra, "⏳ 已排队", interim=True)
    await ch.drain()
    assert ws.streams[-1]["content"] == "⏳ 已排队"
    assert ws.streams[-1]["finish"] is False
    await ch.close()


async def test_fallback_to_proactive_on_stream_error_reconnect_timeout_or_proactive_flag():
    now = [NOW]
    ws, ch = make_channel(clock=lambda: now[0])
    captured = []
    await ch.handle_frame(msg_frame(req_id="cb_err", msg_id="m1"), lambda m: asyncio.sleep(0, result=captured.append(m)))
    e1 = captured[0].extra

    ws.stream_errors = [WeComError("stream expired", errcode=846608, retryable=False)]
    await ch.send(e1, "降级成功")
    assert ws.streams == []
    assert ws.proactive == [{"chat_id": "wrGroup1", "content": "降级成功"}]

    await ch.handle_frame(msg_frame(req_id="cb_reconn", msg_id="m2"), lambda m: asyncio.sleep(0, result=captured.append(m)))
    ws._conn_epoch = 2
    await ch.send(captured[1].extra, "重连后回复")
    assert ws.proactive[-1]["content"] == "重连后回复"

    await ch.handle_frame(msg_frame(req_id="cb_old", msg_id="m3"), lambda m: asyncio.sleep(0, result=captured.append(m)))
    now[0] += 305.0
    await ch.send(captured[2].extra, "超时后回复")
    assert ws.proactive[-1]["content"] == "超时后回复"

    await ch.send(captured[2].extra, "定时推送", proactive=True, retry=False)
    assert ws.proactive[-1]["content"] == "定时推送"

    restarted_extra = {"via": VIA, "channel": "wecom", "chat_id": "u_restart", "req_id": "old_req",
                       "received_at_ms": int(now[0] * 1000)}
    await ch.send(restarted_extra, "重启后补发")
    assert ws.proactive[-1] == {"chat_id": "u_restart", "content": "重启后补发"}
    await ch.close()


async def test_proactive_retry_semantics():
    ws, ch = make_channel()
    extra = {"via": VIA, "channel": "wecom", "chat_id": "u1", "req_id": ""}

    ws.proactive_errors = [WeComError("断开", retryable=True), None]
    await ch.send(extra, "重试成功", proactive=True)
    assert len(ws.proactive) == 1

    ws.proactive_errors = [WeComError("断开", retryable=True)]
    with pytest.raises(SendFailed):
        await ch.send(extra, "只试一次", proactive=True, retry=False)

    ws.proactive_errors = [WeComError("errcode=40003 invalid chatid", errcode=40003, retryable=False), None]
    with pytest.raises(SendFailed, match="40003"):
        await ch.send(extra, "不重试", proactive=True)
    assert len(ws.proactive_errors) == 1

    with pytest.raises(SendFailed, match="chat_id"):
        await ch.send({"via": VIA, "channel": "wecom"}, "无目标", proactive=True)
    await ch.close()


async def test_ws_client_fails_fast_after_max_auth_failures():
    port = _free_port()
    attempts = 0

    async def handler(websocket):
        nonlocal attempts
        attempts += 1
        raw = await websocket.recv()
        frame = json.loads(raw)
        await websocket.send(json.dumps({
            "headers": {"req_id": frame["headers"]["req_id"]},
            "errcode": 40001,
            "errmsg": "invalid secret",
        }))

    async with websockets.serve(handler, "127.0.0.1", port):
        client = WeComWsClient(
            "b1", "wrong", ws_url=f"ws://127.0.0.1:{port}",
            reconnect_delays=(0.01,), max_auth_failures=2,
        )
        with pytest.raises(WeComAuthError, match="40001"):
            await asyncio.wait_for(client.run(lambda _: None), timeout=5.0)
        assert attempts == 2


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def test_ws_client_auth_callback_stream_proactive_heartbeat_and_disconnected():
    port = _free_port()
    received_on_server: list[dict] = []
    server_ws_holder: list = []

    async def handler(websocket):
        server_ws_holder.append(websocket)
        async for raw in websocket:
            frame = json.loads(raw)
            received_on_server.append(frame)
            cmd = frame.get("cmd")
            req_id = frame["headers"]["req_id"]
            if cmd == CMD_SUBSCRIBE:
                ok = frame["body"] == {"bot_id": "b1", "secret": "s1"}
                await websocket.send(json.dumps({
                    "headers": {"req_id": req_id},
                    "errcode": 0 if ok else 40001,
                    "errmsg": "ok" if ok else "bad secret",
                }))
            elif cmd in (CMD_HEARTBEAT, CMD_RESPOND, CMD_SEND):
                await websocket.send(json.dumps({"headers": {"req_id": req_id}, "errcode": 0, "errmsg": "ok"}))

    async with websockets.serve(handler, "127.0.0.1", port):
        ws_url = f"ws://127.0.0.1:{port}"
        await check_credentials("b1", "s1", ws_url=ws_url)
        with pytest.raises(WeComAuthError, match="40001"):
            await check_credentials("b1", "wrong", ws_url=ws_url)

        client = WeComWsClient("b1", "s1", ws_url=ws_url, heartbeat_interval=0.05, reconnect_delays=(0.01,))
        got_frames: list[dict] = []
        run_task = asyncio.create_task(client.run(got_frames.append))
        await client.wait_authenticated(timeout=5.0)
        assert client.is_connected and client.conn_epoch == 1

        srv_ws = server_ws_holder[-1]
        raw_cb = json.dumps(msg_frame(req_id="cb_live", msg_id="m_live", content="你好"))
        await srv_ws.send(raw_cb.replace("你好", "\x07你好"))
        for _ in range(50):
            if got_frames:
                break
            await asyncio.sleep(0.02)
        assert len(got_frames) == 1 and got_frames[0]["body"]["text"]["content"] == "你好"

        await asyncio.gather(
            client.reply_stream("cb_live", "st_1", "思考中", finish=False),
            client.reply_stream("cb_live", "st_1", "完成", finish=True),
        )
        await client.send_markdown("wrGroup1", "主动通知")
        for _ in range(50):
            if any(f.get("cmd") == CMD_HEARTBEAT for f in received_on_server):
                break
            await asyncio.sleep(0.02)
        assert any(f.get("cmd") == CMD_HEARTBEAT for f in received_on_server)
        responds = [f for f in received_on_server if f.get("cmd") == CMD_RESPOND]
        assert [(r["body"]["stream"]["content"], r["body"]["stream"]["finish"]) for r in responds] == [
            ("思考中", False), ("完成", True),
        ]
        sends = [f for f in received_on_server if f.get("cmd") == CMD_SEND]
        assert sends[-1]["body"] == {"chatid": "wrGroup1", "msgtype": "markdown", "markdown": {"content": "主动通知"}}

        conns_before = len(server_ws_holder)
        await srv_ws.send(json.dumps({
            "cmd": CMD_EVENT_CALLBACK,
            "headers": {"req_id": "ev_1"},
            "body": {"msgtype": "event", "event": {"eventtype": EVENT_DISCONNECTED}},
        }))
        with pytest.raises(WeComDisconnectedError):
            await asyncio.wait_for(run_task, timeout=5.0)
        assert len(server_ws_holder) == conns_before


async def test_ws_client_reconnects_when_heartbeat_stalls():
    port = _free_port()
    conn_count = 0

    async def handler(websocket):
        nonlocal conn_count
        conn_count += 1
        my_conn = conn_count
        async for raw in websocket:
            frame = json.loads(raw)
            cmd = frame.get("cmd")
            req_id = frame["headers"]["req_id"]
            if cmd == CMD_SUBSCRIBE:
                await websocket.send(json.dumps({"headers": {"req_id": req_id}, "errcode": 0, "errmsg": "ok"}))
            elif cmd == CMD_HEARTBEAT and my_conn >= 2:
                await websocket.send(json.dumps({"headers": {"req_id": req_id}, "errcode": 0, "errmsg": "ok"}))

    async with websockets.serve(handler, "127.0.0.1", port):
        client = WeComWsClient(
            "b1", "s1", ws_url=f"ws://127.0.0.1:{port}",
            heartbeat_interval=0.04, max_missed_pong=2, reconnect_delays=(0.02,),
        )
        task = asyncio.create_task(client.run(lambda _: None))
        try:
            for _ in range(100):
                if client.conn_epoch >= 2 and client.is_connected:
                    break
                await asyncio.sleep(0.02)
            assert client.conn_epoch >= 2 and conn_count >= 2
        finally:
            await client.close()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def test_runner_check_supports_mixed_dingtalk_and_wecom(tmp_path):
    port = _free_port()

    async def ws_handler(websocket):
        raw = await websocket.recv()
        frame = json.loads(raw)
        req_id = frame["headers"]["req_id"]
        ok = frame["body"]["secret"] == "good_sec"
        await websocket.send(json.dumps({
            "headers": {"req_id": req_id},
            "errcode": 0 if ok else 40001,
            "errmsg": "ok" if ok else "invalid secret",
        }))

    fake_dt = FakeDingTalk()
    nl_transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"session_id": None}))

    async with websockets.serve(ws_handler, "127.0.0.1", port):
        cfg = config.parse({
            "mrouteagent": {"url": "http://127.0.0.1:8730", "token": "tok"},
            "channels": [
                {"type": "dingtalk", "source": "dt", "client_id": "ding123456", "client_secret": "s"},
                {"type": "wecom", "source": "wc-ok", "bot_id": "bot123456", "secret": "good_sec",
                 "ws_url": f"ws://127.0.0.1:{port}"},
                {"type": "wecom", "source": "wc-bad", "bot_id": "bot999999", "secret": "bad_sec",
                 "ws_url": f"ws://127.0.0.1:{port}"},
            ],
        }, tmp_path / "config.toml")
        lines = await runner.check(cfg, mrouteagent_transport=nl_transport, dingtalk_transport=fake_dt.transport())
        assert lines[0].startswith("✅ [dt] mrouteagent")
        assert lines[1].startswith("✅ [dt] 钉钉应用凭据可用")
        assert lines[2].startswith("✅ [wc-ok] mrouteagent")
        assert lines[3].startswith("✅ [wc-ok] 企业微信智能机器人凭据可用")
        assert lines[4].startswith("✅ [wc-bad] mrouteagent")
        assert lines[5].startswith("❌ [wc-bad] 企业微信智能机器人凭据不可用") and "40001" in lines[5]
