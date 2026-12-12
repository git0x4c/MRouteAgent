from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Protocol

from ..channel import Channel, ChannelCapabilities, Deliver, SendFailed
from ..common import DedupCache, KeyedLocks, VIA
from ..config import WeComConfig
from .message import Parsed, parse_frame
from .ws import WeComError, WeComWsClient, generate_req_id

log = logging.getLogger(__name__)

WECOM_CAPABILITIES = ChannelCapabilities(max_length=20480, length_unit="utf8_bytes", max_parts=3)
SEND_RETRY_DELAYS: tuple[float, ...] = (1, 2, 5, 10, 20, 30, 30, 30)
DEDUP_TTL = 600.0
CACHE_MAX = 4096
STREAM_MAX_AGE_MS = 300_000

THINKING_TEXT = "🤔 思考中…"


def progress_text(rounds: int, tool_calls: int) -> str:
    return f"⏳ 思考中…（第 {rounds} 步 · {tool_calls} 次工具）"


class WeComWsLike(Protocol):
    @property
    def is_connected(self) -> bool: ...

    @property
    def conn_epoch(self) -> int: ...

    def has_pending_ack(self, req_id: str) -> bool: ...

    async def run(self, on_message: Callable[[dict], None]) -> None: ...

    async def reply_stream(self, req_id: str, stream_id: str, content: str, *, finish: bool) -> dict: ...

    async def send_markdown(self, chat_id: str, content: str) -> dict: ...

    async def close(self) -> None: ...


@dataclass
class _StreamState:
    stream_id: str
    conn_epoch: int
    finished: bool = False
    last_text: str = ""


class WeComChannel(Channel):
    capabilities = WECOM_CAPABILITIES

    def __init__(self, cfg: WeComConfig, *, ws: WeComWsLike | None = None,
                 retry_delays: tuple[float, ...] = SEND_RETRY_DELAYS,
                 clock: Callable[[], float] = time.time):
        self.source = cfg.source
        self.source_name = cfg.source_name
        self._cfg = cfg
        self._ws: WeComWsLike = ws or WeComWsClient(cfg.bot_id, cfg.secret, ws_url=cfg.ws_url, label=cfg.source)
        self._retry_delays = retry_delays
        self._clock = clock
        self._seen = DedupCache(ttl=DEDUP_TTL, max_size=CACHE_MAX, clock=clock)
        self._conv_locks = KeyedLocks(CACHE_MAX)
        self._stream_locks = KeyedLocks(CACHE_MAX)
        self._live_reqs: OrderedDict[str, int] = OrderedDict()
        self._streams: OrderedDict[str, _StreamState] = OrderedDict()
        self._background: set[asyncio.Task] = set()

    async def run(self, deliver: Deliver) -> None:
        await self._ws.run(lambda frame: self._spawn(self.handle_frame(frame, deliver)))

    async def handle_frame(self, frame: dict, deliver: Deliver) -> None:
        parsed = parse_frame(frame, received_ms=int(self._clock() * 1000))
        if parsed is None:
            return
        reason = self._rejected(parsed)
        if reason:
            log.info("[%s] 丢弃消息 %s：%s", self.source, parsed.incoming.message_id, reason)
            return
        if self._seen.check_and_mark(parsed.incoming.message_id):
            log.info("[%s] 企业微信重推的消息 %s，已处理过", self.source, parsed.incoming.message_id)
            return
        if parsed.req_id:
            self._remember_req(parsed.req_id, self._ws.conn_epoch)
        log.info("[%s] 收到 %s 的消息 %s（%s）", self.source, parsed.incoming.sender_name,
                 parsed.incoming.message_id, parsed.incoming.conversation)
        await deliver(parsed.incoming)

    def _rejected(self, p: Parsed) -> str:
        if p.user_id in self._cfg.block_users:
            return f"发送人 {p.user_id} 在黑名单里"
        if p.is_group and p.chat_id in self._cfg.block_groups:
            return "群在黑名单里"
        return ""

    def _remember_req(self, req_id: str, epoch: int) -> None:
        self._live_reqs[req_id] = epoch
        self._live_reqs.move_to_end(req_id)
        while len(self._live_reqs) > CACHE_MAX:
            self._live_reqs.popitem(last=False)

    def owns(self, extra: dict) -> bool:
        return extra.get("via") == VIA and extra.get("channel") == "wecom"

    def _can_stream(self, req_id: str, extra: dict) -> bool:
        if not req_id or not self._ws.is_connected:
            return False
        if self._live_reqs.get(req_id) != self._ws.conn_epoch:
            return False
        received_ms = extra.get("received_at_ms")
        if received_ms and (self._clock() * 1000 - received_ms) > STREAM_MAX_AGE_MS:
            return False
        state = self._streams.get(req_id)
        return state is None or (not state.finished and state.conn_epoch == self._ws.conn_epoch)

    def _get_or_create_stream(self, req_id: str) -> _StreamState:
        state = self._streams.get(req_id)
        if state is None:
            state = _StreamState(stream_id=generate_req_id("stream"), conn_epoch=self._ws.conn_epoch)
            self._streams[req_id] = state
        self._streams.move_to_end(req_id)
        while len(self._streams) > CACHE_MAX:
            self._streams.popitem(last=False)
        return state

    async def send(self, extra: dict, markdown: str, *, mention: bool = False, retry: bool = True,
                   proactive: bool = False, interim: bool = False) -> None:
        req_id = extra.get("req_id") or ""
        chat_id = extra.get("chat_id") or ""
        async with self._conv_locks.get(chat_id or f"req:{req_id}"):
            if not proactive and await self._try_stream_send(req_id, extra, markdown, finish=not interim):
                return
            await self._send_proactive(chat_id, markdown, retry=retry)

    async def _try_stream_send(self, req_id: str, extra: dict, markdown: str, *, finish: bool) -> bool:
        async with self._stream_locks.get(req_id):
            if not self._can_stream(req_id, extra):
                return False
            state = self._get_or_create_stream(req_id)
            if finish:
                state.finished = True
            try:
                await self._ws.reply_stream(req_id, state.stream_id, markdown, finish=finish)
                state.last_text = markdown
                return True
            except WeComError as e:
                state.finished = True
                log.warning("[%s] 流式回复失败（req_id=%s），改走主动发送：%s", self.source, req_id, e)
                return False

    async def _send_proactive(self, chat_id: str, markdown: str, *, retry: bool) -> None:
        if not chat_id:
            raise SendFailed("附加字段里没有能回到企业微信的 chat_id")
        delays = self._retry_delays if retry else ()
        for attempt in range(len(delays) + 1):
            try:
                await self._ws.send_markdown(chat_id, markdown)
                return
            except WeComError as e:
                if attempt >= len(delays) or not e.retryable:
                    raise SendFailed(str(e)) from e
                log.info("[%s] 主动发送失败，%ss 后重试：%s", self.source, delays[attempt], e)
                await asyncio.sleep(delays[attempt])

    def received(self, extra: dict) -> None:
        req_id = extra.get("req_id") or ""
        if self._can_stream(req_id, extra):
            self._spawn(self._push_progress_frame(req_id, extra, THINKING_TEXT, only_if_empty=True))

    def progress(self, extra: dict, rounds: int, tool_calls: int) -> None:
        req_id = extra.get("req_id") or ""
        if self._can_stream(req_id, extra):
            self._spawn(self._push_progress_frame(req_id, extra, progress_text(rounds, tool_calls)))

    def finished(self, extra: dict, status: str) -> None:
        state = self._streams.get(extra.get("req_id") or "")
        if state is not None:
            state.finished = True

    async def _push_progress_frame(self, req_id: str, extra: dict, text: str, *,
                                   only_if_empty: bool = False) -> None:
        if self._ws.has_pending_ack(req_id):
            return
        async with self._stream_locks.get(req_id):
            if not self._can_stream(req_id, extra):
                return
            state = self._get_or_create_stream(req_id)
            if state.last_text == text or (only_if_empty and state.last_text):
                return
            try:
                await self._ws.reply_stream(req_id, state.stream_id, text, finish=False)
                state.last_text = text
            except WeComError as e:
                log.debug("[%s] 流式进度帧发送失败（忽略）：%s", self.source, e)

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("[%s] 后台任务出错", self.source, exc_info=task.exception())

    async def drain(self) -> None:
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    async def close(self) -> None:
        await self._ws.close()
