"""文件说明：钉钉通道（ADR 0070「钉钉通道」）：收 Stream 消息、过滤去重，按附加字段回消息、贴表情。

- 过滤：没有 senderStaffId 的（外部联系人、其他机器人）、机器人自己的、黑名单里的人和群一律丢弃；
  默认放行，能找到机器人的范围由钉钉应用的可见范围决定。
- 回消息：sessionWebhook 没过期先用它（能真正 @ 人），失败或过期走 OpenAPI；同一段对话串行发送。
- 表情：🤔思考中 → ⏳进度 → 结果；换表情先撤旧的再贴新的，同一条消息上的操作串行；贴上结果后不再被覆盖。
时间：2026-11-23
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Protocol

from ..channel import Channel, Deliver, SendFailed
from ..common import DedupCache, KeyedLocks
from ..config import DingTalkConfig
from .api import DingTalkApi, DingTalkError
from .message import VIA, Parsed, parse_message

log = logging.getLogger(__name__)

TITLE = "mrouteagent"                    # Markdown 消息的标题（通知预览里显示）
WEBHOOK_MARGIN_MS = 60_000           # sessionWebhook 离过期不到 1 分钟就不用了
SEND_RETRY_DELAYS: tuple[float, ...] = (1, 2, 5, 10, 20, 30, 30, 30)  # 结果发送失败的重试间隔，约 2 分钟
DEDUP_TTL = 600.0                    # 记住收过的 msgId 多少秒（钉钉没收到 ack 会重推）
CACHE_MAX = 4096                     # 去重表、顺序锁、表情状态各自最多记多少条

THINKING = "🤔思考中"
FINAL_MARKS = {"succeeded": "🥳完成", "cancelled": "⏹已中断", "over_limit": "⚠️超限", "timeout": "⚠️超限"}
FAILED_MARK = "⚠️失败"
MARK_MAX = 20                        # 钉钉文字表情最多 20 个字


def progress_mark(rounds: int, tool_calls: int) -> str:
    """进度表情文字，如「⏳3步·5工具」。"""
    return f"⏳{int(rounds or 0)}步·{int(tool_calls or 0)}工具"[:MARK_MAX]


def final_mark(status: str) -> str:
    """一轮结束后的表情文字。"""
    return FINAL_MARKS.get(status, FAILED_MARK)


class StreamLike(Protocol):
    """Stream 连接的最小接口，测试里换成假的。"""

    def start(self) -> None: ...

    def close(self) -> None: ...


StreamFactory = Callable[[DingTalkConfig, Callable[[dict], None]], StreamLike]


def default_stream(cfg: DingTalkConfig, on_payload: Callable[[dict], None]) -> StreamLike:
    """真正的钉钉 Stream 连接（延迟导入 SDK，单元测试不需要它）。"""
    from .stream import StreamThread
    return StreamThread(cfg.client_id, cfg.client_secret, on_payload, label=cfg.source)


@dataclass
class _Mark:
    """一条消息上当前贴着的表情。"""

    text: str
    final: bool  # 是不是结果表情；是的话之后的思考中、进度不再覆盖


class DingTalkChannel(Channel):
    """一个钉钉企业内部应用的机器人。"""

    def __init__(self, cfg: DingTalkConfig, *, api: DingTalkApi | None = None,
                 stream_factory: StreamFactory = default_stream,
                 retry_delays: tuple[float, ...] = SEND_RETRY_DELAYS,
                 clock: Callable[[], float] = time.time):
        self.source = cfg.source
        self.source_name = cfg.source_name
        self._cfg = cfg
        self._api = api or DingTalkApi(cfg.client_id, cfg.client_secret)
        self._stream_factory = stream_factory
        self._retry_delays = retry_delays
        self._clock = clock
        self._seen = DedupCache(ttl=DEDUP_TTL, max_size=CACHE_MAX, clock=clock)
        self._locks = KeyedLocks(CACHE_MAX)
        self._marks: OrderedDict[str, _Mark] = OrderedDict()
        self._mark_chains: dict[str, asyncio.Task] = {}
        self._background: set[asyncio.Task] = set()
        self._stream: StreamLike | None = None

    # -- 收 ---------------------------------------------------------------------------
    async def run(self, deliver: Deliver) -> None:
        """启动 Stream 线程，一直跑到被取消。线程里收到的消息切回本事件循环处理。"""
        loop = asyncio.get_running_loop()

        def on_payload(data: dict) -> None:  # 在 Stream 线程里调用
            loop.call_soon_threadsafe(self._spawn, self.handle_payload(data, deliver))

        self._stream = self._stream_factory(self._cfg, on_payload)
        self._stream.start()
        await asyncio.Event().wait()

    async def handle_payload(self, data: dict, deliver: Deliver) -> None:
        """处理一条回调：解析、过滤、去重，通过的交给 deliver。"""
        parsed = parse_message(data, received_ms=int(self._clock() * 1000))
        if parsed is None:
            log.error("[%s] 回调缺少 msgId 或 conversationId，丢弃：keys=%s", self.source, sorted(data))
            return
        reason = self._rejected(parsed)
        if reason:
            log.info("[%s] 丢弃消息 %s：%s", self.source, parsed.incoming.message_id, reason)
            return
        if self._duplicate(parsed.incoming.message_id):
            log.info("[%s] 钉钉重推的消息 %s，已处理过", self.source, parsed.incoming.message_id)
            return
        log.info("[%s] 收到 %s 的消息 %s（%s）", self.source, parsed.incoming.sender_name,
                 parsed.incoming.message_id, parsed.incoming.conversation)
        await deliver(parsed.incoming)

    def _rejected(self, p: Parsed) -> str:
        """过滤规则；返回丢弃的原因，通过时为空串。"""
        if p.chatbot_user_id and p.sender_id == p.chatbot_user_id:
            return "机器人自己的消息"
        if not p.sender_staff_id:
            return "发送人没有 staffId（外部联系人或其他机器人）"
        if p.sender_staff_id in self._cfg.block_users:
            return f"发送人 {p.sender_staff_id} 在黑名单里"
        if p.is_group and p.conversation_id in self._cfg.block_groups:
            return "群在黑名单里"
        return ""

    def _duplicate(self, msg_id: str) -> bool:
        """最近 10 分钟收过这个 msgId 就算重推。"""
        return self._seen.check_and_mark(msg_id)

    # -- 发 ---------------------------------------------------------------------------
    def owns(self, extra: dict) -> bool:
        return extra.get("via") == VIA and extra.get("channel", "dingtalk") == "dingtalk"

    async def send(self, extra: dict, markdown: str, *, mention: bool = False, retry: bool = True,
                   proactive: bool = False, interim: bool = False) -> None:
        delays = self._retry_delays if retry else ()
        key = str(extra.get("conversation_id") or f"dm:{extra.get('user_id')}")
        async with self._lock(key):
            for attempt in range(len(delays) + 1):
                try:
                    via = await self._send_once(extra, markdown, mention)
                    log.debug("[%s] 已发出（%s）", self.source, via)
                    return
                except DingTalkError as e:
                    if attempt >= len(delays) or not e.retryable:
                        raise SendFailed(str(e)) from e
                    log.info("[%s] 发送失败，%ss 后重试：%s", self.source, delays[attempt], e)
                    await asyncio.sleep(delays[attempt])

    async def _send_once(self, extra: dict, markdown: str, mention: bool) -> str:
        """试一次：sessionWebhook（没过期）→ OpenAPI。返回走的通道。"""
        group = extra.get("chat_type") == "group"
        user_id = str(extra.get("user_id") or "")
        webhook = str(extra.get("session_webhook") or "")
        expires = extra.get("webhook_expires_at")
        alive = isinstance(expires, int) and expires - self._clock() * 1000 > WEBHOOK_MARGIN_MS
        if webhook and alive:
            at_ids = [user_id] if mention and group and user_id else []
            try:
                await self._api.post_session_webhook(webhook, _webhook_payload(markdown, at_ids))
                return "webhook"
            except DingTalkError as e:
                log.warning("[%s] sessionWebhook 失败，改走 OpenAPI：%s", self.source, e)
        if group and extra.get("conversation_id"):
            await self._api.send_group_markdown(str(extra["conversation_id"]), TITLE, markdown)
        elif not group and user_id:
            await self._api.send_dm_markdown(user_id, TITLE, markdown)
        else:
            raise DingTalkError("附加字段里没有能回到钉钉的信息", 400)
        return "openapi"

    def _lock(self, key: str) -> asyncio.Lock:
        return self._locks.get(key)

    # -- 表情 -------------------------------------------------------------------------
    def received(self, extra: dict) -> None:
        self._set_mark(extra, THINKING, final=False)

    def progress(self, extra: dict, rounds: int, tool_calls: int) -> None:
        self._set_mark(extra, progress_mark(rounds, tool_calls), final=False)

    def finished(self, extra: dict, status: str) -> None:
        self._set_mark(extra, final_mark(status), final=True)

    def _set_mark(self, extra: dict, text: str, *, final: bool) -> None:
        """把原消息上的表情换成 text：先撤旧的再贴新的，排在这条消息之前的表情操作后面执行。

        不知道原消息上贴着什么（本程序重启过）时，按「还贴着思考中」先撤一次；撤错了只是一次失败的调用。
        """
        msg_id = str(extra.get("msg_id") or "")
        conversation_id = str(extra.get("conversation_id") or "")
        if not msg_id or not conversation_id:
            return
        old = self._marks.get(msg_id)
        if old is not None and (old.final or old.text == text):
            return
        previous = old.text if old is not None else (None if text == THINKING else THINKING)
        self._marks[msg_id] = _Mark(text, final)
        self._marks.move_to_end(msg_id)
        while len(self._marks) > CACHE_MAX:
            self._marks.popitem(last=False)
        before = self._mark_chains.get(msg_id)

        async def change() -> None:
            if before is not None:
                await asyncio.wait([before])
            if previous:
                await self._api.emotion_recall(msg_id, conversation_id, previous)
            await self._api.emotion_reply(msg_id, conversation_id, text)

        task = self._spawn(change())
        self._mark_chains[msg_id] = task

        def forget(done: asyncio.Task) -> None:
            if self._mark_chains.get(msg_id) is done:
                del self._mark_chains[msg_id]

        task.add_done_callback(forget)

    # -- 其它 -------------------------------------------------------------------------
    def _spawn(self, coro) -> asyncio.Task:
        """起一个后台任务并留住引用，异常记日志。"""
        task = asyncio.ensure_future(coro)
        self._background.add(task)
        task.add_done_callback(self._task_done)
        return task

    def _task_done(self, task: asyncio.Task) -> None:
        self._background.discard(task)
        if not task.cancelled() and task.exception() is not None:
            log.error("[%s] 后台任务出错", self.source, exc_info=task.exception())

    async def drain(self) -> None:
        """等后台任务（消息处理、表情）都结束；测试和退出时用。"""
        while self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    async def close(self) -> None:
        if self._stream is not None:
            self._stream.close()
        await self._api.close()


def _webhook_payload(markdown: str, at_ids: list[str]) -> dict:
    """sessionWebhook 的 Markdown 消息体。被 @ 的人要在正文里出现「@staffId」才渲染成 @，没写的补在末尾。"""
    missing = [u for u in at_ids if f"@{u}" not in markdown]
    text = markdown + ("\n\n" + " ".join(f"@{u}" for u in missing) if missing else "")
    payload: dict = {"msgtype": "markdown", "markdown": {"title": TITLE, "text": text}}
    if at_ids:
        payload["at"] = {"atUserIds": at_ids}
    return payload
