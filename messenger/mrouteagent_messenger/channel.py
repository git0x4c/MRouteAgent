"""文件说明：核心与通道之间的契约（ADR 0070「核心与通道」）。

核心（inbound、events）不认识任何通讯软件：通道把平台的消息转成 Incoming 交给核心，核心按附加字段让通道
把回复发回原处、显示进度和结果。附加字段由通道生成、由通道读回，核心不看里面的内容。
时间：2026-11-23
"""
from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Awaitable, Callable


@dataclass(frozen=True)
class Incoming:
    """通道收到的一条、已经过滤和去重的消息，字段与接入接口一一对应（ADR 0057）。"""

    conversation: str           # 会话标识，如钉钉的 group-<群 id>、dm-<staffId>
    conversation_name: str      # 会话名：群名或对方昵称
    kind: str                   # group 或 direct
    sender_id: str              # 发送人 id（钉钉是 staffId）
    sender_name: str            # 发送人昵称
    message_id: str             # 平台的消息 id，同一来源内唯一，作接入接口的幂等键
    text: str | None            # 文字正文；不是文字消息时为 None
    quoted: str | None          # 引用回复时被引用那条的文字；不是引用回复为 None，引用的不是文字时为空串
    extra: dict                 # 附加字段：通道回到原处要用的东西，mrouteagent 原样保存并在事件里带回


Deliver = Callable[[Incoming], Awaitable[None]]


class SendFailed(Exception):
    """回复最终没有发出去（已按通道自己的策略重试过）。"""


@dataclass(frozen=True)
class ChannelCapabilities:
    max_length: int = 6000
    length_unit: str = "chars"
    max_parts: int = 3


class Channel(abc.ABC):
    """一个通讯软件的一个机器人，对应 mrouteagent 里的一个来源。

    并发：所有方法都在同一个事件循环里调用；received、progress、finished 是尽力而为的提示，
    不抛异常、不阻塞调用方。生命周期：run 一直跑到被取消，之后调 close。
    """

    source: str          # 在 mrouteagent 里的来源名
    source_name: str     # 来源显示名
    capabilities: ChannelCapabilities = ChannelCapabilities()

    @abc.abstractmethod
    async def run(self, deliver: Deliver) -> None:
        """连上平台收消息，一直跑；每收到一条可处理的消息调一次 deliver（不等它处理完）。"""

    @abc.abstractmethod
    def owns(self, extra: dict) -> bool:
        """附加字段是不是本通道生成的；不是的事件整条跳过，免得接手别的程序的轮次。"""

    @abc.abstractmethod
    async def send(self, extra: dict, markdown: str, *, mention: bool = False, retry: bool = True,
                   proactive: bool = False, interim: bool = False) -> None: ...

    @abc.abstractmethod
    def received(self, extra: dict) -> None:
        """消息已被 mrouteagent 收下、等着处理（钉钉：原消息贴「思考中」）。"""

    @abc.abstractmethod
    def progress(self, extra: dict, rounds: int, tool_calls: int) -> None:
        """这一轮跑到第几步、调了几次工具（钉钉：原消息表情换成进度文字）。"""

    @abc.abstractmethod
    def finished(self, extra: dict, status: str) -> None:
        """这一轮结束，status 是 succeeded、failed、timeout、cancelled 之一（钉钉：表情换成结果）。"""

    async def close(self) -> None:
        """释放连接等资源。"""
