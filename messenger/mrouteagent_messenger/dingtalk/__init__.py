"""文件说明：钉钉通道包：Stream 收消息、sessionWebhook 与 OpenAPI 回消息、文字表情（ADR 0070）。
时间：2026-11-23
"""
from __future__ import annotations

from ..config import DingTalkConfig
from .api import DingTalkApi, DingTalkError
from .channel import DingTalkChannel


async def check_config(cfg: DingTalkConfig, *, transport=None) -> str:
    api = DingTalkApi(cfg.client_id, cfg.client_secret, transport=transport)
    try:
        await api.access_token()
        return f"✅ [{cfg.source}] 钉钉应用凭据可用（AppKey {cfg.client_id[:6]}…）"
    except DingTalkError as e:
        return f"❌ [{cfg.source}] 钉钉应用凭据不可用：{e}"
    finally:
        await api.close()


__all__ = ["DingTalkChannel", "check_config"]
