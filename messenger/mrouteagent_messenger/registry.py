from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from .channel import Channel
from .config import ChannelConfig, DingTalkConfig, WeComConfig


@dataclass(frozen=True)
class ChannelPlugin:
    type: str
    build: Callable[[Any], Channel]
    check: Callable[..., Awaitable[str]]


def _build_dingtalk(cfg: DingTalkConfig) -> Channel:
    from .dingtalk import DingTalkChannel
    return DingTalkChannel(cfg)


async def _check_dingtalk(cfg: DingTalkConfig, *, dingtalk_transport=None, **_) -> str:
    from .dingtalk import check_config
    return await check_config(cfg, transport=dingtalk_transport)


def _build_wecom(cfg: WeComConfig) -> Channel:
    from .wecom import WeComChannel
    return WeComChannel(cfg)


async def _check_wecom(cfg: WeComConfig, *, wecom_connector=None, **_) -> str:
    from .wecom import check_config
    return await check_config(cfg, connector=wecom_connector)


PLUGINS: dict[str, ChannelPlugin] = {
    "dingtalk": ChannelPlugin(type="dingtalk", build=_build_dingtalk, check=_check_dingtalk),
    "wecom": ChannelPlugin(type="wecom", build=_build_wecom, check=_check_wecom),
}


def build_channel(cfg: ChannelConfig) -> Channel:
    return PLUGINS[cfg.type].build(cfg)


async def check_channel(cfg: ChannelConfig, **kwargs) -> str:
    return await PLUGINS[cfg.type].check(cfg, **kwargs)
