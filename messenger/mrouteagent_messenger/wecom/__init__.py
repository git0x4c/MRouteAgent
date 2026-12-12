from __future__ import annotations

from ..config import WeComConfig
from .channel import WeComChannel
from .ws import WeComError, check_credentials, default_connector


async def check_config(cfg: WeComConfig, *, connector=None) -> str:
    conn = default_connector if connector is None else connector
    try:
        await check_credentials(cfg.bot_id, cfg.secret, ws_url=cfg.ws_url, connector=conn)
        return f"✅ [{cfg.source}] 企业微信智能机器人凭据可用（BotID {cfg.bot_id[:6]}…）"
    except WeComError as e:
        return f"❌ [{cfg.source}] 企业微信智能机器人凭据不可用：{e}"


__all__ = ["WeComChannel", "WeComError", "check_config"]
