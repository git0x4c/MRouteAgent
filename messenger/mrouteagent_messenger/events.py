"""文件说明：出站：订阅一个来源的 mrouteagent 事件流，把每一轮的结果交给通道发回去。与平台无关。

- 读和处理分开：读的协程只把事件放进本地队列，连接上的数据一直被及时读走；处理的协程按顺序一个个处理，
  处理完（发出去或放弃）才把编号落盘。重连时从收到的最大编号往后要，重启时从落盘的编号往后要；
  编号不大于已处理的一律跳过，补发造成的重复就此去掉。
- 回到哪里全看事件里带回的附加字段；附加字段不是本通道生成的事件整条跳过（ADR 0070）。
- notice 事件（ADR 0073）：值守主动外发的通知，经附加字段校验后直接发出；发不出去记日志放弃，
  编号照常落盘，不重试，也不占「处理中」配额。
- 由消息（或 /compact）触发的轮次：超过 1 分钟先发一条「处理中」（每个会话每天最多一条，落盘），
  progress 事件让通道显示进度，结束时群里 @ 提问的人，并让通道显示结果。定时任务推送不 @，也不动任何原消息上的标记。
时间：2026-11-23
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .channel import Channel, SendFailed
from .mrouteagent import MRouteAgentClient, MRouteAgentError
from .render import PROGRESS_TEXT, finished_text, split_reply
from .state import DailyProgressStore, LastEventStore

log = logging.getLogger(__name__)

PROGRESS_AFTER = 60.0       # 一轮超过这么久还没结束，补发一条「处理中」；每个会话每天最多一条
PROGRESS_INTERVAL = 20.0    # 进度至多这么久显示一次
RECONNECT_DELAYS: tuple[float, ...] = (1, 2, 5, 10, 30)
DONE_MAX = 1024             # 记住多少个最近结束的轮次


@dataclass
class _Turn:
    """一轮由消息触发、还没结束的轮次。"""

    extra: dict
    conversation: str                                         # 事件里的会话标识；「处理中」每天的配额按它算
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)  # 「处理中」和结果不交错
    finished: bool = False
    timer: asyncio.Task | None = None                          # 到点发「处理中」的任务
    last_progress: float = 0.0                                 # 上次显示进度的单调时钟


class EventPump:
    """一个来源的事件流读取与处理。run 一直跑到被取消。"""

    def __init__(self, mrouteagent: MRouteAgentClient, channel: Channel, store: LastEventStore,
                 daily: DailyProgressStore, *,
                 progress_after: float = PROGRESS_AFTER, progress_interval: float = PROGRESS_INTERVAL,
                 reconnect_delays: tuple[float, ...] = RECONNECT_DELAYS):
        self._mrouteagent = mrouteagent
        self._channel = channel
        self._store = store
        self._daily = daily
        self._progress_after = progress_after
        self._progress_interval = progress_interval
        self._reconnect_delays = reconnect_delays
        self._turns: dict[str, _Turn] = {}
        self._done: OrderedDict[str, None] = OrderedDict()  # 最近结束的轮次，晚到的进度不再显示
        self._queue: asyncio.Queue[dict] = asyncio.Queue()
        self._received = store.value  # 收到的最大编号：重连时从它往后要，不必等处理完
        self.connected = False

    @property
    def last_id(self) -> int:
        """处理完的最大事件编号。"""
        return self._store.value

    async def run(self) -> None:
        """一直跑：读事件流（断了退避重连）并处理。"""
        self._received = max(self._received, self._store.value)
        worker = asyncio.create_task(self._process_loop(), name=f"events-process:{self._mrouteagent.source}")
        try:
            await self._read_loop()
        finally:
            worker.cancel()
            for turn in self._turns.values():
                if turn.timer:
                    turn.timer.cancel()

    async def _read_loop(self) -> None:
        """读事件流放进队列；按 mrouteagent 的回应决定多久后重连。"""
        failures = 0
        source = self._mrouteagent.source
        while True:
            delay = self._reconnect_delays[min(failures, len(self._reconnect_delays) - 1)]
            try:
                log.info("[%s] 连接 mrouteagent 事件流（after=%s）", source, self._received)
                async for event in self._mrouteagent.events(self._received):
                    if not self.connected:
                        self.connected = True
                        log.info("[%s] mrouteagent 事件流已连上", source)
                    failures = 0
                    if event.get("type") == "ready":
                        # 这条连接从哪个编号之后推（ADR 0057）。还没有编号（-1）时记下它，
                        # 之后重连从这里补发，不会漏掉中间的事件。
                        start = _event_id({"id": event.get("after")})
                        if start is not None and self._received < 0:
                            self._received = start
                            self._store.save(start)
                        continue
                    event_id = _event_id(event)
                    if event_id is not None:
                        self._received = max(self._received, event_id)
                    await self._queue.put(event)
                log.info("[%s] mrouteagent 事件流被对方关闭，%ss 后重连", source, delay)
                failures += 1
            except MRouteAgentError as e:
                failures += 1
                if e.status == 404:
                    delay = 30
                    log.warning("[%s] mrouteagent 没有打开「接入」（404），%ss 后再试", source, delay)
                elif e.status in (401, 403):
                    delay = 60
                    log.error("[%s] mrouteagent 拒绝了事件流（HTTP %s，令牌无效或没勾「外部 API 接入」），%ss 后再试",
                              source, e.status, delay)
                else:
                    log.warning("[%s] %s；%ss 后重连", source, e, delay)
            except asyncio.CancelledError:
                raise
            except Exception:
                failures += 1
                log.exception("[%s] 读事件流出错，%ss 后重连", source, delay)
            self.connected = False
            await asyncio.sleep(delay)

    async def _process_loop(self) -> None:
        while True:
            event = await self._queue.get()
            await self.process(event)

    async def process(self, event: dict) -> None:
        """处理一个事件并把编号落盘；编号不大于已处理的跳过（补发造成的重复）。"""
        event_id = _event_id(event)
        if event_id is not None and event_id <= self._store.value:
            return
        try:
            await self._handle(event)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("处理事件 %s 出错，跳过", event_id)
        if event_id is not None:
            self._store.save(event_id)

    async def _handle(self, event: dict) -> None:
        kind = event.get("type")
        data = event.get("data") or {}
        task_id = str(event.get("task_id") or "")
        conversation = str(event.get("conversation") or "")
        extra = data.get("extra") if isinstance(data.get("extra"), dict) else {}
        if not self._channel.owns(extra):
            log.debug("事件 %s 的附加字段不是本程序生成的，跳过", event.get("id"))
            return
        by_message = data.get("trigger") == "message"
        if kind == "notice":
            # 值守的主动外发（ADR 0073）：一条写给这个会话的通知，直接发出。
            # 失败记日志放弃：编号照常落盘，不重试，也不占「处理中」配额。
            text = str(data.get("text") or "")
            if text:
                try:
                    await self._channel.send(extra, text, mention=False, retry=False, proactive=True)
                except SendFailed as e:
                    log.error("值守通知发不出去，放弃（conversation=%s）：%s", conversation, e)
            return
        if kind == "turn_started":
            if by_message and task_id and task_id not in self._turns:
                turn = _Turn(extra, conversation)
                turn.timer = asyncio.create_task(self._progress_later(turn), name=f"progress:{task_id}")
                self._turns[task_id] = turn
        elif kind == "progress":
            turn = self._turns.get(task_id)
            if by_message and turn is None and task_id and task_id not in self._done:
                # 重启前已处理过它的 turn_started：不再补「处理中」，进度照常显示
                turn = self._turns[task_id] = _Turn(extra, conversation)
            if by_message and turn is not None and not turn.finished:
                now = time.monotonic()
                if now - turn.last_progress >= self._progress_interval:
                    turn.last_progress = now
                    self._channel.progress(extra, int(data.get("rounds") or 0), int(data.get("tool_calls") or 0))
        elif kind == "turn_finished":
            await self._finished(task_id, data, extra, by_message)
        else:
            log.debug("忽略事件类型 %s", kind)

    async def _finished(self, task_id: str, data: dict, extra: dict, by_message: bool) -> None:
        """发结果（长的拆成几条），再让通道显示结果；结果发不出去就放弃这一轮。"""
        turn = self._turns.pop(task_id, None)
        self._done[task_id] = None
        while len(self._done) > DONE_MAX:
            self._done.popitem(last=False)
        if turn is not None:
            turn.finished = True
            if turn.timer:
                turn.timer.cancel()
            await turn.lock.acquire()  # 正在发的「处理中」先落地，结果排在它后面
            turn.lock.release()
        mode = data.get("mode") or "chat"
        status = data.get("status") or "failed"
        text = finished_text(mode, status, data.get("result"), data.get("error"))
        # 由消息触发的对话回复 @ 提问的人（只在群里，由通道判断）；定时任务推送、压缩的短提示不 @
        mention = by_message and mode == "chat"
        caps = self._channel.capabilities
        parts = split_reply(text, limit=caps.max_length, max_parts=caps.max_parts, unit=caps.length_unit)
        delivered = True
        for i, part in enumerate(parts):
            try:
                await self._channel.send(
                    extra, part, mention=mention and i == 0, proactive=(not by_message) or i > 0,
                )
            except SendFailed as e:
                log.error("结果发不出去，放弃这一轮（task=%s）：%s", task_id, e)
                delivered = False
                break
        if by_message:
            # 结果没送到时显示失败，免得原消息上挂着「完成」却什么也没收到
            self._channel.finished(extra, status if delivered else "failed")

    async def _progress_later(self, turn: _Turn) -> None:
        """到点还没结束就发一条「处理中」；每个会话每天最多一条，失败不占名额，不重试。"""
        await asyncio.sleep(self._progress_after)
        async with turn.lock:
            if turn.finished:
                return
            # 没有会话标识时退回旧行为：这一轮最多发一条，不跨轮次计数
            if turn.conversation and not self._daily.claim(turn.conversation):
                return
            try:
                await self._channel.send(turn.extra, PROGRESS_TEXT, retry=False, interim=True)
            except SendFailed as e:
                if turn.conversation:
                    self._daily.release(turn.conversation)
                log.info("「处理中」没发出去（忽略）：%s", e)


def _event_id(event: dict) -> int | None:
    """事件编号；没有或不是整数时为 None。"""
    value = event.get("id")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
