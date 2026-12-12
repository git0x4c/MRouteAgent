"""文件说明：钉钉 Stream 机器人回调 → 统一的来信（Incoming）和附加字段（ADR 0070「附加字段」）。

字段名与 dingtalk-stream SDK 的 ChatbotMessage 一致，引用回复的结构已真机核对。只做解析，不做过滤；
过滤在通道里。
时间：2026-11-23
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from ..channel import Incoming
from ..common import QUOTED_TEXT_LIMIT, VIA

WEBHOOK_DEFAULT_TTL_MS = 90 * 60 * 1000  # 钉钉没给 sessionWebhook 过期时间时按 90 分钟算


@dataclass(frozen=True)
class Parsed:
    """一条回调解析的结果：来信本身，加上过滤要看的几个身份字段。"""

    incoming: Incoming
    sender_staff_id: str    # 发送人 staffId；外部联系人、其他机器人没有，为空串
    sender_id: str          # 发送人的加密 id
    chatbot_user_id: str    # 本机器人的加密 id，等于 sender_id 时是机器人自己的消息
    conversation_id: str    # 钉钉会话 id（openConversationId）
    is_group: bool


def parse_message(data: dict, *, received_ms: int) -> Parsed | None:
    """解析一条机器人消息回调；缺 msgId 或 conversationId 时返回 None。received_ms 是收到的毫秒时间戳。"""
    msg_id = str(data.get("msgId") or "")
    conversation_id = str(data.get("conversationId") or "")
    if not msg_id or not conversation_id:
        return None
    is_group = str(data.get("conversationType") or "2") != "1"
    staff_id = str(data.get("senderStaffId") or "")
    nick = str(data.get("senderNick") or "") or staff_id
    text_obj = data.get("text") if isinstance(data.get("text"), dict) else {}
    msgtype = str(data.get("msgtype") or "text")
    text = text_obj.get("content") if msgtype == "text" and isinstance(text_obj.get("content"), str) else None
    if msgtype == "text" and text is None:
        text = ""
    extra = {
        "via": VIA,
        "chat_type": "group" if is_group else "dm",
        "conversation_id": conversation_id,
        "user_id": staff_id,
        "sender_nick": nick,
        "msg_id": msg_id,
        "session_webhook": str(data.get("sessionWebhook") or ""),
        "webhook_expires_at": _expires_at(data.get("sessionWebhookExpiredTime"), received_ms),
    }
    if is_group:
        conversation = f"group-{conversation_id}"
        name = str(data.get("conversationTitle") or "") or "群聊"
    else:
        conversation = f"dm-{staff_id}"
        name = nick
    incoming = Incoming(
        conversation=conversation,
        conversation_name=name,
        kind="group" if is_group else "direct",
        sender_id=staff_id,
        sender_name=nick,
        message_id=msg_id,
        text=text,
        quoted=quoted_text(text_obj),
        extra=extra,
    )
    return Parsed(incoming=incoming, sender_staff_id=staff_id, sender_id=str(data.get("senderId") or ""),
                  chatbot_user_id=str(data.get("chatbotUserId") or ""), conversation_id=conversation_id,
                  is_group=is_group)


def _expires_at(value: object, received_ms: int) -> int:
    """sessionWebhook 的过期毫秒时间戳；钉钉没给或给的不是正整数时按收到后 90 分钟算。"""
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return received_ms + WEBHOOK_DEFAULT_TTL_MS
    return value


def quoted_text(text_obj: dict) -> str | None:
    """引用回复时被引用那条的文字（钉钉放在 `text.repliedMsg`）；不是引用回复为 None。

    文本消息取 `text`，富文本把各段 `text` 拼起来，卡片（机器人自己的回复）把里面所有字符串按顺序拼起来，
    其他类型为空串；超过上限截断。
    """
    replied = text_obj.get("repliedMsg")
    if not isinstance(replied, dict):
        return None
    content = replied.get("content")
    if isinstance(content, str):
        text = content
    elif not isinstance(content, dict):
        text = ""
    elif isinstance(content.get("text"), str):
        text = content["text"]
    elif isinstance(content.get("richText"), list):
        text = "".join(str(p["text"]) for p in content["richText"]
                       if isinstance(p, dict) and isinstance(p.get("text"), str))
    elif "cardContent" in content:
        text = "\n".join(_strings(content["cardContent"]))
    else:
        text = ""
    return text[:QUOTED_TEXT_LIMIT]


def _strings(value: object, depth: int = 0) -> list[str]:
    """JSON 值里的全部非空字符串，按出现顺序；本身是 JSON 的字符串也拆开。层数有上限，防畸形输入。"""
    if depth > 8:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped[:1] in ("{", "["):
            try:
                return _strings(json.loads(stripped), depth + 1)
            except ValueError:
                pass
        return [stripped] if stripped else []
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v, depth + 1)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v, depth + 1)]
    return []
