"""文件说明：装配与运行：按配置给每个通道配一个接入客户端、入站处理和事件流，一起跑；以及 `check` 的自检。
时间：2026-11-23
"""
from __future__ import annotations

import asyncio
import logging
from typing import Callable

import httpx

from .channel import Channel
from .config import ChannelConfig, Config
from .events import EventPump
from .inbound import Inbound
from .mrouteagent import MRouteAgentClient, MRouteAgentError
from .registry import build_channel, check_channel
from .state import DailyProgressStore, LastEventStore

log = logging.getLogger(__name__)

ChannelFactory = Callable[[ChannelConfig], Channel]
CHECK_CONVERSATION = "__mrouteagent_messenger_check__"  # 自检时查状态用的会话标识，不会新建会话


async def serve(config: Config, *, make_channel: ChannelFactory = build_channel,
                mrouteagent_transport: httpx.AsyncBaseTransport | None = None) -> None:
    """一直跑所有通道；任何一个通道或事件流意外退出时，停下全部并把异常抛出去。"""
    channels: list[Channel] = []
    clients: list[MRouteAgentClient] = []
    tasks: list[asyncio.Task] = []
    try:
        for cfg in config.channels:
            channel = make_channel(cfg)
            channels.append(channel)
            client = MRouteAgentClient(config.mrouteagent.url, config.mrouteagent.token, channel.source,
                                       transport=mrouteagent_transport)
            clients.append(client)
            store = LastEventStore(config.home / f"last_event_id.{channel.source}")
            daily = DailyProgressStore(config.home / f"progress_sent.{channel.source}.json")
            pump = EventPump(client, channel, store, daily)
            inbound = Inbound(client, channel)
            tasks.append(asyncio.create_task(pump.run(), name=f"events:{channel.source}"))
            tasks.append(asyncio.create_task(channel.run(inbound.handle), name=f"channel:{channel.source}"))
            log.info("通道 %s 已启动（来源 %s，mrouteagent %s）", type(channel).__name__, channel.source,
                     config.mrouteagent.url)
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
        for task in done:
            if not task.cancelled() and task.exception() is not None:
                raise task.exception()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for channel in channels:
            await channel.close()
        for client in clients:
            await client.close()


async def check(config: Config, *, mrouteagent_transport: httpx.AsyncBaseTransport | None = None,
                dingtalk_transport: httpx.AsyncBaseTransport | None = None,
                wecom_connector=None) -> list[str]:
    """自检：逐通道检查 mrouteagent 接入状态，并委托各通道插件检查自身凭据。
    返回每一项的结果行（以 ✅ 或 ❌ 开头）。"""
    lines: list[str] = []
    for cfg in config.channels:
        client = MRouteAgentClient(config.mrouteagent.url, config.mrouteagent.token, cfg.source,
                                   transport=mrouteagent_transport)
        try:
            await client.status(CHECK_CONVERSATION)
            lines.append(f"✅ [{cfg.source}] mrouteagent {config.mrouteagent.url}：接入已打开，令牌可用")
        except MRouteAgentError as e:
            lines.append(f"❌ [{cfg.source}] mrouteagent {config.mrouteagent.url}：{e.user_text().lstrip('⚠️ ')}（{e}）")
        finally:
            await client.close()
        lines.append(await check_channel(cfg, dingtalk_transport=dingtalk_transport, wecom_connector=wecom_connector))
    return lines
