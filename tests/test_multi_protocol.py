"""Tests for multi-protocol LLM support: OpenAI Responses API & Anthropic Messages API."""

from __future__ import annotations

import json
import httpx
import pytest
from fastapi.testclient import TestClient

from mrouteagent import llm
from mrouteagent.app import State, create_app


def _sse_response(events: list[tuple[str | None, dict]], status: int = 200) -> httpx.Response:
    chunks: list[str] = []
    for ev, payload in events:
        if ev:
            chunks.append(f"event: {ev}\n")
        chunks.append(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n")
    body = "".join(chunks).encode("utf-8")
    return httpx.Response(status, content=body, headers={"content-type": "text/event-stream"})


def test_endpoint_url_and_protocol_resolution():
    assert llm.resolve_api_protocol({}) == "chat_completions"
    assert llm.resolve_api_protocol({"provider_api_protocol": "responses"}) == "responses"
    assert llm.resolve_api_protocol({"provider_api_protocol": "responses", "api_protocol": "anthropic"}) == "anthropic"

    assert llm.build_endpoint_url("https://api.example.com/v1", "chat_completions") == "https://api.example.com/v1/chat/completions"
    assert llm.build_endpoint_url("https://cf.api.fan/v1", "responses") == "https://cf.api.fan/v1/responses"
    assert llm.build_endpoint_url("https://cf.api.fan", "responses") == "https://cf.api.fan/v1/responses"
    assert llm.build_endpoint_url("https://cf.api.fan", "anthropic") == "https://cf.api.fan/v1/messages"
    assert llm.build_endpoint_url("https://cf.api.fan/v1", "anthropic") == "https://cf.api.fan/v1/messages"
    assert llm.build_endpoint_url("https://cf.api.fan/v1/messages", "anthropic") == "https://cf.api.fan/v1/messages"

    # Auto cache_strategy turns on anthropic breakpoints for anthropic protocol even on custom gateways.
    assert llm.resolve_cache_strategy({
        "base_url": "https://cf.api.fan",
        "model": "claude-sonnet-4-5",
        "provider_api_protocol": "anthropic",
        "cache_strategy": "auto",
    }) == "anthropic"
    assert llm.resolve_cache_strategy({
        "base_url": "https://cf.api.fan",
        "model": "claude-sonnet-4-5",
        "provider_api_protocol": "anthropic",
        "cache_strategy": "off",
    }) == "off"


@pytest.mark.asyncio
async def test_responses_protocol_request_and_streaming_tool_call():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _sse_response([
            ("response.created", {"type": "response.created", "response": {"id": "resp_123"}}),
            ("response.reasoning_summary_text.delta", {"type": "response.reasoning_summary_text.delta", "delta": "thinking..."}),
            ("response.output_text.delta", {"type": "response.output_text.delta", "delta": "Checking now."}),
            ("response.output_item.added", {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"id": "fc_1", "type": "function_call", "call_id": "call_abc", "name": "read", "arguments": ""},
            }),
            ("response.function_call_arguments.delta", {
                "type": "response.function_call_arguments.delta",
                "output_index": 1,
                "item_id": "fc_1",
                "delta": '{"path": "a.py"}',
            }),
            ("response.completed", {
                "type": "response.completed",
                "response": {
                    "id": "resp_123",
                    "status": "completed",
                    "usage": {
                        "input_tokens": 1200,
                        "output_tokens": 85,
                        "total_tokens": 1285,
                        "input_tokens_details": {"cached_tokens": 900},
                    },
                },
            }),
        ])

    model = {
        "id": 2,
        "model": "gpt-6.1-sol",
        "base_url": "https://cf.api.fan/v1",
        "api_key": "sk-test",
        "provider_api_protocol": "responses",
        "cache_strategy": "openai_key",
        "effort_param": "reasoning_effort",
        "effort_value": "high",
        "max_output_tokens": 4096,
    }
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Inspect a.py"},
        {
            "role": "assistant",
            "content": "Running ls first.",
            "tool_calls": [{"id": "call_prev", "type": "function", "function": {"name": "ls", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "call_prev", "content": "a.py\nb.py"},
    ]
    tools = [{
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    }]
    deltas: list[tuple[str, str]] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await llm.chat(
            model, messages, tools,
            session_id="sess_1",
            client=client,
            on_delta=lambda kind, chunk: deltas.append((kind, chunk)),
        )

    assert captured["url"] == "https://cf.api.fan/v1/responses"
    assert captured["headers"]["authorization"] == "Bearer sk-test"
    body = captured["body"]
    assert body["model"] == "gpt-6.1-sol"
    assert body["instructions"] == "Be concise."
    assert body["store"] is False
    assert body["stream"] is True
    assert body["prompt_cache_key"] == "sess_1"
    assert body["max_output_tokens"] == 4096
    assert body["reasoning"] == {"effort": "high"}
    assert body["tools"][0] == {
        "type": "function",
        "name": "read",
        "description": "Read a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    }
    types_in = [it["type"] for it in body["input"]]
    assert types_in == ["message", "message", "function_call", "function_call_output"]
    assert body["input"][2]["call_id"] == "call_prev"
    assert body["input"][3]["call_id"] == "call_prev"

    assert res["id"] == "resp_123"
    assert res["finish_reason"] == "tool_calls"
    assert res["message"]["content"] == "Checking now."
    assert res["message"]["reasoning_content"] == "thinking..."
    assert res["message"]["tool_calls"] == [{
        "id": "call_abc",
        "type": "function",
        "function": {"name": "read", "arguments": '{"path": "a.py"}'},
    }]
    assert res["usage"] == {
        "prompt_tokens": 1200,
        "completion_tokens": 85,
        "total_tokens": 1285,
        "prompt_tokens_details": {"cached_tokens": 900},
    }
    assert ("reasoning", "thinking...") in deltas
    assert ("content", "Checking now.") in deltas


@pytest.mark.asyncio
async def test_anthropic_protocol_request_and_streaming_tool_call():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return _sse_response([
            ("message_start", {
                "type": "message_start",
                "message": {
                    "id": "msg_01abc",
                    "usage": {
                        "input_tokens": 200,
                        "cache_creation_input_tokens": 300,
                        "cache_read_input_tokens": 1500,
                        "output_tokens": 1,
                    },
                },
            }),
            ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Let me inspect."}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Calling ping."}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            ("content_block_start", {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "ping", "input": {}}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"text":'}}),
            ("content_block_delta", {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '"ok"}'}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            ("content_block_start", {"type": "content_block_start", "index": 3, "content_block": {"type": "tool_use", "id": "toolu_2", "name": "pwd", "input": {}}}),
            ("content_block_stop", {"type": "content_block_stop", "index": 3}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 64}}),
            ("message_stop", {"type": "message_stop"}),
        ])

    model = {
        "id": 3,
        "model": "claude-fable-5-2",
        "base_url": "https://cf.api.fan",
        "api_key": "sk-anth",
        "provider_api_protocol": "anthropic",
        "cache_strategy": "auto",
        "effort_param": "reasoning_budget",
        "effort_value": "8192",
    }
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "First ask"},
        {
            "role": "assistant",
            "content": "Checking",
            "tool_calls": [
                {"id": "toolu_prev1", "type": "function", "function": {"name": "a", "arguments": '{"x":1}'}},
                {"id": "toolu_prev2", "type": "function", "function": {"name": "b", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_prev1", "content": "res1"},
        {"role": "tool", "tool_call_id": "toolu_prev2", "content": "res2"},
        {"role": "user", "content": "Now ping"},
    ]
    tools = [{
        "type": "function",
        "function": {
            "name": "ping",
            "description": "Reply to a ping.",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        },
    }]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await llm.chat(model, messages, tools, tool_choice="auto", client=client)

    assert captured["url"] == "https://cf.api.fan/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-anth"
    assert captured["headers"]["anthropic-version"] == llm.ANTHROPIC_VERSION
    assert "authorization" not in captured["headers"]

    body = captured["body"]
    assert body["model"] == "claude-fable-5-2"
    assert body["max_tokens"] > 8192
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 8192}
    assert body["system"] == [{"type": "text", "text": "You are helpful.", "cache_control": {"type": "ephemeral"}}]
    assert body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][0]["input_schema"]["properties"]["text"]["type"] == "string"
    assert body["tool_choice"] == {"type": "auto"}

    # Consecutive tool results + trailing user message merged into a single user turn!
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    tail_blocks = body["messages"][-1]["content"]
    assert [b["type"] for b in tail_blocks] == ["tool_result", "tool_result", "text"]
    assert tail_blocks[-1]["cache_control"] == {"type": "ephemeral"}

    assert res["id"] == "msg_01abc"
    assert res["finish_reason"] == "tool_calls"
    assert res["message"]["content"] == "Calling ping."
    assert res["message"]["reasoning_content"] == "Let me inspect."
    assert res["message"]["tool_calls"] == [
        {"id": "toolu_1", "type": "function", "function": {"name": "ping", "arguments": '{"text":"ok"}'}},
        {"id": "toolu_2", "type": "function", "function": {"name": "pwd", "arguments": "{}"}},
    ]
    assert res["usage"]["prompt_tokens"] == 2000  # 200 + 300 + 1500
    assert res["usage"]["completion_tokens"] == 64
    assert res["usage"]["prompt_tokens_details"]["cached_tokens"] == 1500


@pytest.mark.asyncio
async def test_stream_errors_raise_llm_error():
    def resp_err(_req: httpx.Request) -> httpx.Response:
        return _sse_response([("response.failed", {"type": "response.failed", "response": {"error": {"message": "boom"}}})])

    def anth_err(_req: httpx.Request) -> httpx.Response:
        return _sse_response([("error", {"type": "error", "error": {"type": "overloaded_error", "message": "busy"}})])

    async with httpx.AsyncClient(transport=httpx.MockTransport(resp_err)) as c:
        with pytest.raises(llm.LLMError, match="boom"):
            await llm.chat({"id": 1, "model": "m", "base_url": "https://x/v1", "api_protocol": "responses"},
                           [{"role": "user", "content": "hi"}], client=c)

    async with httpx.AsyncClient(transport=httpx.MockTransport(anth_err)) as c:
        with pytest.raises(llm.LLMError, match="overloaded_error"):
            await llm.chat({"id": 1, "model": "m", "base_url": "https://x", "api_protocol": "anthropic"},
                           [{"role": "user", "content": "hi"}], client=c)


def test_api_provider_and_model_protocol_crud_and_models_v1_fallback(tmp_path, monkeypatch):
    state = State(tmp_path / "data.db")
    tok = state.db.new_default_token
    headers = {"Authorization": f"Bearer {tok}"}
    app = create_app(state)
    with TestClient(app) as client:
        r = client.post("/api/providers", headers=headers, json={
            "name": "packy-cc",
            "base_url": "https://cf.api.fan",
            "api_key": "sk-1",
            "api_protocol": "anthropic",
        })
        assert r.status_code == 200, r.text
        pid = r.json()["id"]

        bad = client.post("/api/providers", headers=headers, json={
            "name": "bad",
            "base_url": "https://x",
            "api_protocol": "grpc",
        })
        assert bad.status_code == 400

        provs = client.get("/api/providers").json()
        assert provs[0]["api_protocol"] == "anthropic"

        # Bare host /models 404 falls back to /v1/models
        called_urls: list[str] = []

        async def fake_get(url: str, hdrs: dict, timeout: float = 10.0) -> httpx.Response:
            called_urls.append(url)
            if url.endswith("/v1/models"):
                return httpx.Response(200, json={"data": [{"id": "claude-fable-5-2"}]})
            return httpx.Response(404, text="not found")

        monkeypatch.setattr(llm, "get_through_outlets", fake_get)
        rm = client.get(f"/api/providers/{pid}/models")
        assert rm.status_code == 200, rm.text
        assert rm.json()["models"] == ["claude-fable-5-2"]
        assert called_urls == ["https://cf.api.fan/models", "https://cf.api.fan/v1/models"]

        # Model inherits provider protocol by default, and can override explicitly
        m1 = client.post("/api/models", headers=headers, json={
            "provider_id": pid, "model": "claude-fable-5-2", "tier": 1, "context_window": 200000,
        })
        assert m1.status_code == 200, m1.text
        mid = m1.json()["id"]
        models = client.get("/api/models").json()
        assert models[0]["api_protocol"] == ""
        assert models[0]["provider_api_protocol"] == "anthropic"

        upd = client.put(f"/api/models/{mid}", headers=headers, json={
            "provider_id": pid, "model": "claude-fable-5-2", "tier": 1, "context_window": 200000,
            "api_protocol": "responses",
        })
        assert upd.status_code == 200, upd.text
        models = client.get("/api/models").json()
        assert models[0]["api_protocol"] == "responses"
        assert llm.resolve_api_protocol(state.db.get_model(mid)) == "responses"
    state.db.close()
