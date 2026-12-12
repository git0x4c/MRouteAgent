"""文件说明：发回聊天里的文字：长回复拆分、结果与失败提示、状态、帮助、引用拼接。与平台无关。
时间：2026-11-23
"""
from __future__ import annotations

import time

# 一条消息的上限（钉钉 Markdown），超过就拆，最多拆 3 条
PART_LIMIT = 6000
MAX_PARTS = 3
TRUNCATED_NOTE = "\n\n…（回复太长，后面的已省略，完整内容请到 mrouteagent 的「接入」页查看）"

UNSUPPORTED_TEXT = "暂不支持图片和文件，请发文字"
EMPTY_TEXT = "请在 @我 之后写上要说的话，发 `/help` 查看指令"
PROGRESS_TEXT = "⏳ 仍在处理中，完成后发送结果（`/stop` 可中断）"
QUEUED_TEXT = "⏳ 已排队，上一条处理完就开始"

HELP_TEXT = """\
**指令**
- `/new` 开始新的会话（之前的会话留在 mrouteagent 里）
- `/stop` 中断正在跑的这一轮，排队的消息一并取消
- `/status` 查看会话与运行状态
- `/compact` 把当前会话的历史压缩成摘要，上下文立刻变短（可在后面写要特别保留什么）
- `/help` 显示本帮助

直接发文字就是在和 mrouteagent 对话；群里所有人共用一个会话。暂不支持图片和文件。"""


def _measure(text: str, unit: str) -> int:
    return len(text.encode("utf-8")) if unit == "utf8_bytes" else len(text)


def _prefix(text: str, max_len: int, unit: str) -> str:
    if unit == "utf8_bytes":
        return text.encode("utf-8")[:max_len].decode("utf-8", errors="ignore")
    return text[:max_len]


def split_reply(text: str, limit: int = PART_LIMIT, max_parts: int = MAX_PARTS, *,
                unit: str = "chars") -> list[str]:
    text = text or ""
    if _measure(text, unit) <= limit:
        return [text]
    chunk = limit - (24 if unit == "utf8_bytes" else 16)
    parts: list[str] = []
    rest = text
    while rest and len(parts) < max_parts:
        if _measure(rest, unit) <= chunk:
            parts.append(rest)
            rest = ""
            break
        head = _prefix(rest, chunk, unit)
        cut = head.rfind("\n", len(head) // 2)
        if cut <= 0:
            cut = len(head)
        parts.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    if rest:
        room = chunk - _measure(TRUNCATED_NOTE, unit)
        parts[-1] = _prefix(parts[-1], room, unit) + TRUNCATED_NOTE
    if len(parts) > 1:
        total = len(parts)
        parts = [f"{p}\n\n（{i}/{total}）" if i < total else p for i, p in enumerate(parts, start=1)]
    return parts


def finished_text(mode: str, status: str, result: str | None, error: str | None) -> str:
    """一轮结束后发回去的话；mode 是 chat 或 compact。"""
    reason = (error or "").strip() or "没有给出原因"
    if mode == "compact":
        if status == "succeeded":
            return "🗜️ 已压缩上下文，接下来的对话从摘要继续"
        if status == "cancelled":
            return "⏹ 压缩已取消，会话没有改动"
        return f"❌ 压缩失败：{_one_line(reason)}"
    if status == "succeeded":
        return (result or "").strip() or "（这一轮没有回复内容）"
    if status == "cancelled":
        return "⏹ 已中断"
    if status in ("over_limit", "timeout"):  # timeout: the name before mrouteagent ADR 0103
        conclusion = (result or "").strip()
        if conclusion:
            return f"⚠️ 这一轮超限（{_one_line(reason)}），以下是根据已有进展给出的结论：\n\n{conclusion}"
        return f"❌ 这一轮超限了，没有结论：{_one_line(reason)}"
    return f"❌ 这一轮失败：{_one_line(reason)}"


def status_text(st: dict, now: float | None = None) -> str:
    """`/status` 的回复，st 是接入接口 status 的返回。"""
    if not st.get("session_id"):
        return "当前没有会话，发一条消息就会新建"
    now = time.time() if now is None else now
    lines = [f"**会话** {st.get('title') or st['session_id']}（共 {st.get('turns') or 0} 轮）"]
    if st.get("cwd"):
        lines.append(f"- 目录：`{st['cwd']}`")
    if st.get("model"):
        lines.append(f"- 模型：{st['model']}")
    ctx = st.get("context") or {}
    if ctx.get("window"):
        tokens = ctx.get("tokens") or 0
        lines.append(f"- 上下文：{tokens} / {ctx['window']}（{100 * tokens / ctx['window']:.0f}%）")
    running = st.get("running")
    if running:
        started = running.get("started_at")
        elapsed = f"，已跑 {_duration(now - started)}" if started else ""
        what = "压缩" if running.get("mode") == "compact" else "这一轮"
        lines.append(f"- 运行中：{what}第 {running.get('rounds') or 0} 步，"
                     f"调了 {running.get('tool_calls') or 0} 次工具{elapsed}")
    else:
        lines.append("- 运行中：无")
    if st.get("queued"):
        lines.append(f"- 排队：{st['queued']} 条")
    last = st.get("last")
    if last and last.get("status"):
        lines.append(f"- 最近一轮：{_STATUS_NAMES.get(last['status'], last['status'])}")
    return "\n".join(lines)


def compose_text(text: str, quoted: str | None) -> str:
    """送给 mrouteagent 的正文：引用回复时，把被引用的那条拼在前面（聊天软件里只有新打的字在正文里）。"""
    text = (text or "").strip()
    if quoted is None:
        return text
    q = quoted.strip()
    if q:
        quote = "\n".join("> " + line for line in q.splitlines())
        head = f"（引用了一条消息）\n{quote}"
    else:
        head = "（引用了一条非文字消息，或机器人自己的回复，内容看不到）"
    return f"{head}\n\n{text}" if text else head


_STATUS_NAMES = {"succeeded": "成功", "failed": "失败", "over_limit": "超限", "timeout": "超限", "cancelled": "已取消",
                 "running": "运行中", "queued": "排队中"}


def _one_line(text: str, limit: int = 500) -> str:
    """把原因压成一行，过长截断。"""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def _duration(seconds: float) -> str:
    """秒数写成「3 分 5 秒」这样。"""
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} 秒"
    if seconds < 3600:
        return f"{seconds // 60} 分 {seconds % 60} 秒"
    return f"{seconds // 3600} 小时 {seconds % 3600 // 60} 分"
