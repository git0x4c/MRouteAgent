from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from typing import Any, Callable

import websockets

from ..common import KeyedLocks
from ..config import DEFAULT_WECOM_WS_URL

log = logging.getLogger(__name__)

CMD_SUBSCRIBE = "aibot_subscribe"
CMD_HEARTBEAT = "ping"
CMD_RESPOND = "aibot_respond_msg"
CMD_SEND = "aibot_send_msg"
CMD_MSG_CALLBACK = "aibot_msg_callback"
CMD_EVENT_CALLBACK = "aibot_event_callback"
EVENT_DISCONNECTED = "disconnected_event"

HEARTBEAT_INTERVAL = 30.0
MAX_MISSED_PONG = 2
CONNECT_TIMEOUT = 15.0
AUTH_TIMEOUT = 10.0
REPLY_ACK_TIMEOUT = 5.0
MAX_AUTH_FAILURES = 5
RECONNECT_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b-\x0d\x0e-\x1f]")


class WeComError(Exception):
    def __init__(self, message: str, *, errcode: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.errcode = errcode
        self.retryable = retryable


class WeComAuthError(WeComError):
    def __init__(self, message: str, *, errcode: int | None = None):
        super().__init__(message, errcode=errcode, retryable=False)


class WeComDisconnectedError(WeComError):
    def __init__(self, message: str):
        super().__init__(message, retryable=False)


def generate_req_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time() * 1000)}_{secrets.token_hex(4)}"


def decode_frame(raw: str | bytes) -> dict | None:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        data = json.loads(_CONTROL_CHARS_RE.sub("", raw))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def default_connector(url: str, *, open_timeout: float = CONNECT_TIMEOUT):
    return websockets.connect(url, open_timeout=open_timeout, ping_interval=None, close_timeout=5.0)


class WeComWsClient:
    def __init__(self, bot_id: str, secret: str, *, ws_url: str = DEFAULT_WECOM_WS_URL, label: str = "wecom",
                 connector: Callable[..., Any] = default_connector,
                 heartbeat_interval: float = HEARTBEAT_INTERVAL,
                 max_missed_pong: int = MAX_MISSED_PONG,
                 auth_timeout: float = AUTH_TIMEOUT,
                 reply_ack_timeout: float = REPLY_ACK_TIMEOUT,
                 reconnect_delays: tuple[float, ...] = RECONNECT_DELAYS,
                 max_auth_failures: int = MAX_AUTH_FAILURES):
        self._bot_id = bot_id
        self._secret = secret
        self._ws_url = ws_url
        self._label = label
        self._connector = connector
        self._heartbeat_interval = heartbeat_interval
        self._max_missed_pong = max_missed_pong
        self._auth_timeout = auth_timeout
        self._reply_ack_timeout = reply_ack_timeout
        self._reconnect_delays = reconnect_delays
        self._max_auth_failures = max_auth_failures

        self._ws: Any = None
        self._authenticated = False
        self._conn_epoch = 0
        self._missed_pong = 0
        self._closed = False
        self._req_locks = KeyedLocks(4096)
        self._pending_acks: dict[str, asyncio.Future[dict]] = {}
        self._ready = asyncio.Event()

    @property
    def is_connected(self) -> bool:
        return self._ws is not None and self._authenticated

    @property
    def conn_epoch(self) -> int:
        return self._conn_epoch

    def has_pending_ack(self, req_id: str) -> bool:
        return req_id in self._pending_acks

    async def wait_authenticated(self, timeout: float | None = None) -> None:
        await asyncio.wait_for(self._ready.wait(), timeout=timeout)

    async def run(self, on_message: Callable[[dict], None]) -> None:
        reconnect_attempts = 0
        auth_failures = 0
        while not self._closed:
            delay: float | None = None
            try:
                try:
                    async with self._connector(self._ws_url, open_timeout=CONNECT_TIMEOUT) as ws:
                        await self._authenticate(ws)
                        self._ws = ws
                        self._authenticated = True
                        self._conn_epoch += 1
                        self._missed_pong = 0
                        reconnect_attempts = 0
                        auth_failures = 0
                        self._ready.set()
                        log.info("[%s] 企业微信长连接已认证（bot_id=%s…）", self._label, self._bot_id[:6])
                        await self._session_loop(ws, on_message)
                finally:
                    self._clear_connection("企业微信长连接已断开")
                if not self._closed:
                    delay = self._backoff(reconnect_attempts)
                    reconnect_attempts += 1
                    log.warning("[%s] 企业微信长连接已关闭，%ss 后重连", self._label, delay)
            except (asyncio.CancelledError, WeComDisconnectedError):
                raise
            except WeComAuthError as e:
                auth_failures += 1
                log.error("[%s] 企业微信长连接认证失败（%d/%d）：%s", self._label,
                          auth_failures, self._max_auth_failures, e)
                if auth_failures >= self._max_auth_failures:
                    raise
                delay = self._backoff(auth_failures - 1)
            except (OSError, websockets.WebSocketException, WeComError) as e:
                if not self._closed:
                    delay = self._backoff(reconnect_attempts)
                    reconnect_attempts += 1
                    log.warning("[%s] 企业微信长连接断开，%ss 后重连：%s", self._label, delay, e)
            if delay is not None and not self._closed:
                await asyncio.sleep(delay)

    def _backoff(self, attempt: int) -> float:
        return self._reconnect_delays[min(attempt, len(self._reconnect_delays) - 1)]

    async def _authenticate(self, ws: Any) -> None:
        req_id = generate_req_id(CMD_SUBSCRIBE)
        frame = {
            "cmd": CMD_SUBSCRIBE,
            "headers": {"req_id": req_id},
            "body": {"bot_id": self._bot_id, "secret": self._secret},
        }
        await ws.send(json.dumps(frame, ensure_ascii=False))
        try:
            resp = await asyncio.wait_for(self._recv_ack(ws, req_id), timeout=self._auth_timeout)
        except asyncio.TimeoutError as e:
            raise WeComError(f"等待 {CMD_SUBSCRIBE} 认证回执超时（{self._auth_timeout}s）", retryable=True) from e
        errcode = resp.get("errcode", 0)
        if errcode != 0:
            raise WeComAuthError(f"errcode={errcode} {resp.get('errmsg', '')}".strip(), errcode=errcode)

    @staticmethod
    async def _recv_ack(ws: Any, req_id: str) -> dict:
        while True:
            resp = decode_frame(await ws.recv())
            if resp and (resp.get("headers") or {}).get("req_id") == req_id:
                return resp

    async def _session_loop(self, ws: Any, on_message: Callable[[dict], None]) -> None:
        hb = asyncio.create_task(self._heartbeat_loop(ws), name=f"wecom-hb:{self._label}")
        try:
            async for raw in ws:
                frame = decode_frame(raw)
                if frame is not None:
                    self._dispatch_frame(frame, on_message)
        finally:
            hb.cancel()
            await asyncio.gather(hb, return_exceptions=True)

    async def _heartbeat_loop(self, ws: Any) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_interval)
            if self._missed_pong >= self._max_missed_pong:
                log.warning("[%s] 连续 %d 次心跳未收到回执，主动断开以触发重连", self._label, self._missed_pong)
                await ws.close()
                return
            self._missed_pong += 1
            ping_frame = {"cmd": CMD_HEARTBEAT, "headers": {"req_id": generate_req_id(CMD_HEARTBEAT)}}
            try:
                await ws.send(json.dumps(ping_frame, ensure_ascii=False))
            except (OSError, websockets.WebSocketException) as e:
                log.warning("[%s] 发送心跳失败：%s", self._label, e)
                return

    def _dispatch_frame(self, frame: dict, on_message: Callable[[dict], None]) -> None:
        cmd = frame.get("cmd") or ""
        req_id = (frame.get("headers") or {}).get("req_id") or ""

        if cmd == CMD_MSG_CALLBACK:
            on_message(frame)
            return

        if cmd == CMD_EVENT_CALLBACK:
            event_type = ((frame.get("body") or {}).get("event") or {}).get("eventtype") or ""
            if event_type == EVENT_DISCONNECTED:
                log.error("[%s] 收到 disconnected_event：同一机器人建立了新的长连接，停止重连", self._label)
                raise WeComDisconnectedError("同一企业微信机器人建立了新连接，当前连接已被服务端踢下线")
            return

        if req_id.startswith(CMD_HEARTBEAT):
            if frame.get("errcode", 0) == 0:
                self._missed_pong = 0
            else:
                log.warning("[%s] 心跳回执异常：errcode=%s errmsg=%s",
                            self._label, frame.get("errcode"), frame.get("errmsg", ""))
            return

        fut = self._pending_acks.get(req_id)
        if fut and not fut.done():
            fut.set_result(frame)

    async def send_frame(self, cmd: str, req_id: str, body: dict, *, timeout: float | None = None) -> dict:
        ack_timeout = self._reply_ack_timeout if timeout is None else timeout
        async with self._req_locks.get(req_id):
            ws = self._ws
            if ws is None or not self._authenticated:
                raise WeComError("企业微信长连接未就绪", retryable=True)
            fut: asyncio.Future[dict] = asyncio.get_running_loop().create_future()
            self._pending_acks[req_id] = fut
            payload = json.dumps({"cmd": cmd, "headers": {"req_id": req_id}, "body": body}, ensure_ascii=False)
            try:
                await ws.send(payload)
                resp = await asyncio.wait_for(fut, timeout=ack_timeout)
            except asyncio.TimeoutError as e:
                raise WeComError(f"{cmd} 等待回执超时（{ack_timeout}s）", retryable=True) from e
            except (OSError, websockets.WebSocketException) as e:
                raise WeComError(f"{cmd} 发送失败：{type(e).__name__}: {e}", retryable=True) from e
            finally:
                self._pending_acks.pop(req_id, None)

            errcode = resp.get("errcode", 0)
            if errcode != 0:
                raise WeComError(f"{cmd} 失败：errcode={errcode} {resp.get('errmsg', '')}".strip(),
                                 errcode=errcode, retryable=False)
            return resp

    async def reply_stream(self, req_id: str, stream_id: str, content: str, *, finish: bool) -> dict:
        return await self.send_frame(
            CMD_RESPOND,
            req_id,
            {"msgtype": "stream", "stream": {"id": stream_id, "finish": finish, "content": content}},
        )

    async def send_markdown(self, chat_id: str, content: str) -> dict:
        return await self.send_frame(
            CMD_SEND,
            generate_req_id(CMD_SEND),
            {"chatid": chat_id, "msgtype": "markdown", "markdown": {"content": content}},
        )

    def _clear_connection(self, reason: str) -> None:
        self._authenticated = False
        self._ws = None
        self._ready.clear()
        for req_id, fut in list(self._pending_acks.items()):
            if not fut.done():
                fut.set_exception(WeComError(f"{reason}（req_id={req_id}）", retryable=True))
        self._pending_acks.clear()

    async def close(self) -> None:
        self._closed = True
        ws = self._ws
        self._clear_connection("客户端主动关闭")
        if ws is not None:
            await ws.close()


async def check_credentials(bot_id: str, secret: str, *, ws_url: str = DEFAULT_WECOM_WS_URL,
                            connector: Callable[..., Any] = default_connector,
                            timeout: float = AUTH_TIMEOUT) -> None:
    client = WeComWsClient(bot_id, secret, ws_url=ws_url, connector=connector, auth_timeout=timeout)
    try:
        async with connector(ws_url, open_timeout=timeout) as ws:
            await client._authenticate(ws)
    except (OSError, websockets.WebSocketException) as e:
        raise WeComError(f"无法连接企业微信长连接地址：{type(e).__name__}: {e}", retryable=True) from e
