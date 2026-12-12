"""文件说明：入站：通道交来的一条消息 → mrouteagent 的接入接口。与平台无关。

- 只收文字（引用回复时把被引用那条拼在前面）；不是文字的回「暂不支持」。
- `/new` `/stop` `/status` `/compact` `/help` 翻译成接入接口的操作，其它 `/xxx` 照常交给模型。
- 同一段对话的消息按到达顺序一条条送进 mrouteagent，mrouteagent 的排队顺序因此和聊天里一致。
时间：2026-11-23
"""
from __future__ import annotations

import asyncio
import logging

from .channel import Channel, Incoming, SendFailed
from .common import KeyedLocks
from .mrouteagent import MRouteAgentClient, MRouteAgentError
from .render import EMPTY_TEXT, HELP_TEXT, QUEUED_TEXT, UNSUPPORTED_TEXT, compose_text, status_text

log = logging.getLogger(__name__)

COMMANDS = frozenset({"new", "stop", "status", "compact", "help"})
LOCK_CACHE_MAX = 4096  # 记住多少段对话的顺序锁；淘汰最久没用的


def parse_command(text: str) -> tuple[str, str] | None:
    """`/name 参数` → (name, 参数)；不是认识的指令返回 None（原样交给模型）。"""
    text = text.strip()
    if not text.startswith("/"):
        return None
    head, _, arg = text[1:].partition(" ")
    name = head.strip().lower()
    return (name, arg.strip()) if name in COMMANDS else None


class Inbound:
    """一个通道的入站处理：把 Incoming 送进 mrouteagent，必要时直接回一句话。"""

    def __init__(self, mrouteagent: MRouteAgentClient, channel: Channel):
        self._mrouteagent = mrouteagent
        self._channel = channel
        self._locks = KeyedLocks(LOCK_CACHE_MAX)

    def _lock(self, conversation: str) -> asyncio.Lock:
        """这段对话的顺序锁。被淘汰的锁若仍有人持有，只会让极少数并发消息失去先后保证。"""
        return self._locks.get(conversation)

    async def handle(self, msg: Incoming) -> None:
        """处理一条消息；所有错误都在这里转成回复或日志，不往外抛。"""
        async with self._lock(msg.conversation):
            try:
                await self._handle(msg)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("处理消息出错（message_id=%s）", msg.message_id)

    async def _handle(self, msg: Incoming) -> None:
        if msg.text is None:
            await self._reply(msg, UNSUPPORTED_TEXT)
            return
        text = msg.text.strip()
        command = parse_command(text)
        if command:
            await self._command(msg, *command)
            return
        body = compose_text(text, msg.quoted)
        if not body:
            await self._reply(msg, EMPTY_TEXT)
            return
        try:
            result = await self._mrouteagent.send_message({
                "source_name": self._channel.source_name,
                "conversation": msg.conversation,
                "conversation_name": msg.conversation_name,
                "kind": msg.kind,
                "sender": {"id": msg.sender_id, "name": msg.sender_name},
                "message_id": msg.message_id,
                "text": body,
                "extra": msg.extra,
            })
        except MRouteAgentError as e:
            log.warning("送消息失败：%s", e)
            await self._reply(msg, e.user_text())
            return
        duplicate = bool(result.get("duplicate"))
        log.info("已送进 mrouteagent：%s task=%s duplicate=%s waiting=%s", msg.conversation,
                 result.get("task_id"), duplicate, result.get("waiting"))
        if duplicate:
            return  # 平台重推的同一条：第一次已经处理过
        self._channel.received(msg.extra)
        if result.get("waiting"):
            await self._reply(msg, QUEUED_TEXT, interim=True)

    async def _command(self, msg: Incoming, name: str, arg: str) -> None:
        """五个指令；结果直接回一句话，压缩的结果等事件流里的 turn_finished 再回。"""
        conversation = msg.conversation
        try:
            if name == "help":
                text = HELP_TEXT
            elif name == "new":
                await self._mrouteagent.new_session(conversation)
                text = "🆕 已开始新会话，之后的消息在新会话里处理（之前的会话留在 mrouteagent 里）"
            elif name == "stop":
                n = int((await self._mrouteagent.stop(conversation)).get("cancelled") or 0)
                text = f"⏹ 已中断（取消了 {n} 条）" if n else "当前没有在跑或排队的消息"
            elif name == "status":
                text = status_text(await self._mrouteagent.status(conversation))
            else:  # compact
                result = await self._mrouteagent.compact(conversation, arg, extra=msg.extra,
                                                     message_id=msg.message_id)
                self._channel.received(msg.extra)
                if not result.get("waiting"):
                    return
                await self._reply(msg, "⏳ 压缩已排队，当前这一轮结束后开始", interim=True)
                return
        except MRouteAgentError as e:
            log.warning("指令 /%s 失败：%s", name, e)
            text = e.user_text()
        await self._reply(msg, text)

    async def _reply(self, msg: Incoming, markdown: str, *, interim: bool = False) -> None:
        """直接回一句话；发不出去只记日志。"""
        try:
            await self._channel.send(msg.extra, markdown, interim=interim)
        except SendFailed as e:
            log.warning("回复失败（%s）：%s", msg.conversation, e)
