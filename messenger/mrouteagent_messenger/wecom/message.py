from __future__ import annotations

import re
from dataclasses import dataclass

from ..channel import Incoming
from ..common import QUOTED_TEXT_LIMIT, VIA

CMD_MSG_CALLBACK = "aibot_msg_callback"
_LEADING_MENTION_RE = re.compile(r"^@[^\s\u2005]+(?:[\s\u2005]+|$)")


@dataclass(frozen=True)
class Parsed:
    incoming: Incoming
    user_id: str
    chat_id: str
    is_group: bool
    req_id: str


def strip_leading_mention(text: str) -> str:
    return _LEADING_MENTION_RE.sub("", text.lstrip(), count=1)


def quoted_text(quote: dict | None) -> str | None:
    if not quote:
        return None
    qtype = quote.get("msgtype")
    if qtype in ("text", "voice"):
        text = (quote.get(qtype) or {}).get("content") or ""
    elif qtype == "mixed":
        items = (quote.get("mixed") or {}).get("msg_item") or []
        text = "".join((item.get("text") or {}).get("content") or ""
                       for item in items if item.get("msgtype") == "text")
    else:
        text = ""
    return text[:QUOTED_TEXT_LIMIT]


def parse_frame(frame: dict, *, received_ms: int) -> Parsed | None:
    if frame.get("cmd") != CMD_MSG_CALLBACK:
        return None
    req_id = (frame.get("headers") or {}).get("req_id") or ""
    body = frame.get("body") or {}
    msg_id = body.get("msgid") or ""
    sender = body.get("from") or {}
    user_id = sender.get("userid") or ""
    if not msg_id or not user_id:
        return None

    is_group = body.get("chattype") == "group"
    chat_id = body.get("chatid") or ""
    if is_group and not chat_id:
        return None

    reply_chat_id = chat_id if is_group else user_id
    sender_name = sender.get("name") or user_id

    if body.get("msgtype") == "text":
        raw = (body.get("text") or {}).get("content") or ""
        text: str | None = strip_leading_mention(raw) if is_group else raw
    else:
        text = None

    if is_group:
        conversation = f"group-{chat_id}"
        name = (body.get("chatname") or "").strip() or f"群聊-{chat_id[:16]}"
    else:
        conversation = f"dm-{user_id}"
        name = sender_name

    extra = {
        "via": VIA,
        "channel": "wecom",
        "chat_type": "group" if is_group else "dm",
        "chat_id": reply_chat_id,
        "user_id": user_id,
        "msg_id": msg_id,
        "req_id": req_id,
        "received_at_ms": received_ms,
    }
    incoming = Incoming(
        conversation=conversation,
        conversation_name=name,
        kind="group" if is_group else "direct",
        sender_id=user_id,
        sender_name=sender_name,
        message_id=msg_id,
        text=text,
        quoted=quoted_text(body.get("quote")),
        extra=extra,
    )
    return Parsed(incoming=incoming, user_id=user_id, chat_id=chat_id, is_group=is_group, req_id=req_id)
