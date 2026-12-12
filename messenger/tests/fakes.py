"""文件说明：测试用的假 mrouteagent 客户端、假通道和假钉钉接口。
时间：2026-11-23
"""
from __future__ import annotations

import asyncio
import json

import httpx

from mrouteagent_messenger.channel import Channel, SendFailed
from mrouteagent_messenger.mrouteagent import MRouteAgentError


class FakeMRouteAgent:
    """接入接口的假客户端：记录调用，按 results 返回、按 errors 抛错；events 按 streams 逐次产出。"""

    source = "dingtalk"

    def __init__(self):
        self.calls: list[tuple[str, object]] = []
        self.results: dict[str, dict] = {}
        self.errors: dict[str, MRouteAgentError] = {}
        self.streams: list[list[dict] | MRouteAgentError] = []  # 每次连接产出的事件，或连接时抛的错
        self.connected_after: list[int] = []
        self.delay = 0.0

    async def _call(self, name: str, arg, default: dict) -> dict:
        self.calls.append((name, arg))
        if self.delay:
            await asyncio.sleep(self.delay)
        if name in self.errors:
            raise self.errors[name]
        return self.results.get(name, default)

    async def send_message(self, body: dict) -> dict:
        return await self._call("send", body, {"session_id": "s_1", "task_id": "rcpt_1", "duplicate": False,
                                               "waiting": False})

    async def new_session(self, conversation: str) -> dict:
        return await self._call("new", conversation, {"ok": True, "previous_session_id": None})

    async def stop(self, conversation: str) -> dict:
        return await self._call("stop", conversation, {"cancelled": 0})

    async def compact(self, conversation: str, instructions: str = "", *, extra=None, message_id: str = "") -> dict:
        return await self._call("compact", (conversation, instructions, extra, message_id),
                                {"session_id": "s_1", "task_id": "rcpt_c", "waiting": False})

    async def status(self, conversation: str) -> dict:
        return await self._call("status", conversation, {"session_id": None})

    async def events(self, after: int):
        self.connected_after.append(after)
        if not self.streams:
            await asyncio.Event().wait()
        item = self.streams.pop(0)
        if isinstance(item, MRouteAgentError):
            raise item
        for event in item:
            yield event


class FakeChannel(Channel):
    """记录发出的消息和标记的假通道；附加字段带 via=test 的才算自己的。"""

    source = "dingtalk"
    source_name = "钉钉"

    def __init__(self):
        self.sent: list[dict] = []
        self.sent_flags: list[tuple[bool, bool]] = []
        self.marks: list[tuple] = []
        self.fail = False
        self.send_delay = 0.0

    async def run(self, deliver) -> None:
        await asyncio.Event().wait()

    def owns(self, extra: dict) -> bool:
        return extra.get("via") == "test"

    async def send(self, extra: dict, markdown: str, *, mention: bool = False, retry: bool = True,
                   proactive: bool = False, interim: bool = False) -> None:
        if self.send_delay:
            await asyncio.sleep(self.send_delay)
        if self.fail:
            raise SendFailed("boom")
        self.sent.append({"to": extra.get("to"), "text": markdown, "mention": mention, "retry": retry})
        self.sent_flags.append((proactive, interim))

    def received(self, extra: dict) -> None:
        self.marks.append(("received", extra.get("to")))

    def progress(self, extra: dict, rounds: int, tool_calls: int) -> None:
        self.marks.append(("progress", extra.get("to"), rounds, tool_calls))

    def finished(self, extra: dict, status: str) -> None:
        self.marks.append(("finished", extra.get("to"), status))


class FakeDingTalk:
    """钉钉出站接口的假服务端（httpx.MockTransport）：记录每个请求，按路径给回应。

    responses[路径关键字] 是一组依次使用的 (状态码, JSON)；用完后重复最后一个。默认都成功。
    """

    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        self.responses: dict[str, list[tuple[int, dict]]] = {}

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content) if request.content else {}
        self.requests.append((url, body))
        for key, steps in self.responses.items():
            if key in url:
                status, data = steps.pop(0) if len(steps) > 1 else steps[0]
                return httpx.Response(status, json=data)
        if "oauth2/accessToken" in url:
            return httpx.Response(200, json={"accessToken": "at-1", "expireIn": 7200})
        if "sendBySession" in url:
            return httpx.Response(200, json={"errcode": 0, "errmsg": "ok"})
        return httpx.Response(200, json={})

    def calls(self, key: str) -> list[dict]:
        """路径里含 key 的请求体。"""
        return [body for url, body in self.requests if key in url]

    def emotions(self) -> list[tuple[str, str]]:
        """表情操作序列：(reply|recall, 文字)。"""
        out = []
        for url, body in self.requests:
            if "/emotion/" in url:
                out.append(("reply" if url.endswith("/reply") else "recall", body["textEmotion"]["text"]))
        return out
