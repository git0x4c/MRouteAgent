"""OpenAI-compatible chat completions client (streaming).

One call either returns an assistant message or raises LLMError. What counts
as a failure is deliberately narrow and mechanical: no first token within the
first-token timeout, the stream going silent for longer than the idle timeout
once output has started, a network error, a non-200 response, or an empty
reply. The caller reacts to any LLMError by failing over to another model.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import os
import platform
import time
import uuid
from typing import Any, Callable

import httpx

from . import __version__

def windows_system_proxy() -> str:
    """The proxy Windows itself is configured to use, if any, as a URL.

    Browsers honor this setting, but httpx only reads proxy environment
    variables, so a server that browses through the system proxy needs this
    read out of the registry to reach the internet the same way.
    """
    if platform.system() != "Windows":
        return ""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings") as key:
            enabled, _ = winreg.QueryValueEx(key, "ProxyEnable")
            if not enabled:
                return ""
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
            return server if "://" in server else f"http://{server}"
    except OSError:
        return ""


async def get_through_outlets(url: str, headers: dict[str, str], timeout: float = 10.0) -> httpx.Response:
    """GET `url`，依次试本机的每个出口，直到连上为止。

    服务可能在代理后面，对话流量经别的途径（代理环境变量、Windows 系统代理）出去，所以直连
    不通时逐个出口重试再放弃；没有代理环境变量时前两种尝试相同，只试直连。所有出口都连不上
    时抛出最后一个 httpx.HTTPError；连上了就原样返回，不论 HTTP 状态。面板「列出可用模型」
    和模型导入的探测（ADR 0072）共用它。
    """
    attempts: list[dict] = []
    if any(v.lower() in ("http_proxy", "https_proxy", "all_proxy") for v in os.environ):
        attempts += [{"trust_env": True}, {"trust_env": False}]
    else:
        attempts += [{"trust_env": False}]
    system_proxy = windows_system_proxy()
    if system_proxy:
        attempts.append({"trust_env": False, "proxy": system_proxy})
    last: httpx.HTTPError | None = None
    for kw in attempts:
        try:
            async with httpx.AsyncClient(follow_redirects=True, timeout=timeout, **kw) as client:
                return await client.get(url, headers=headers)
        except httpx.HTTPError as e:
            last = e
    assert last is not None
    raise last


# The header a conversation's id travels in. The name is OpenCode's (its Go
# plan requires it); other providers ignore a header they do not know.
SESSION_HEADER = "x-opencode-session"

# Per-model prompt cache protocol strategy.
CACHE_STRATEGIES = ("auto", "openai_key", "anthropic", "off")


def resolve_cache_strategy(model: dict) -> str:
    """Resolve the active prompt-caching protocol for `model`.

    - 'openai_key': sends OpenAI-standard `prompt_cache_key` in the request body.
    - 'anthropic': attaches `cache_control: {"type": "ephemeral"}` breakpoints on
      system prompt, last tool definition, and the tail message.
    - 'off': sends neither (relies solely on provider implicit prefix caching).
    - 'auto': conservatively enables 'anthropic' for Anthropic/OpenRouter-Claude
      endpoints and 'openai_key' for OpenAI endpoints, leaving generic gateways
      untouched so strict OpenAI-compatible servers never reject unknown fields.
    """
    raw = str(model.get("cache_strategy") or "auto").strip().lower()
    if raw in ("openai_key", "anthropic", "off"):
        return raw
    base = str(model.get("base_url") or "").lower()
    name = str(model.get("model") or "").lower()
    if "anthropic" in base or ("openrouter.ai" in base and "claude" in name):
        return "anthropic"
    if "api.openai.com" in base:
        return "openai_key"
    return "off"


def _mark_cache_control_message(msg: dict) -> dict:
    """Return a shallow copy of `msg` with `cache_control: ephemeral` on its tail block."""
    content = msg.get("content")
    if isinstance(content, str):
        if not content:
            return msg
        return {**msg, "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]}
    if isinstance(content, list) and content:
        parts = list(content)
        last = parts[-1]
        if isinstance(last, dict):
            parts[-1] = {**last, "cache_control": {"type": "ephemeral"}}
            return {**msg, "content": parts}
    return msg


def apply_anthropic_cache_breakpoints(
    wire: list[dict], tools: list[dict] | None
) -> tuple[list[dict], list[dict] | None]:
    """Attach ephemeral cache breakpoints without mutating caller objects.

    Breakpoints are placed on:
    1. System prompt (index 0 when role == 'system')
    2. Last tool definition (covers the entire stable tools prefix)
    3. Last non-system message with content (keeps multi-turn history cached)
    """
    out_msgs = list(wire)
    if out_msgs and out_msgs[0].get("role") == "system":
        out_msgs[0] = _mark_cache_control_message(out_msgs[0])
    if len(out_msgs) >= 2:
        for idx in range(len(out_msgs) - 1, 0, -1):
            marked = _mark_cache_control_message(out_msgs[idx])
            if marked is not out_msgs[idx]:
                out_msgs[idx] = marked
                break
    out_tools = None
    if tools:
        out_tools = list(tools)
        out_tools[-1] = {**out_tools[-1], "cache_control": {"type": "ephemeral"}}
    return out_msgs, out_tools


class LLMError(Exception):
    """One failed model call.

    `timeout` tells the two kinds apart: the model was still thinking when a
    deadline passed, or something else broke. A turn that only ever timed out
    still records its wait in the delivery flow (ADR 0100).

    `status` is the HTTP status the provider answered with, when there was one:
    a 4xx/5xx is the provider's verdict on this call and is not retried on the
    same model (ADR 0102 revision). A timeout, a network error, an empty reply
    or an error inside the stream carries no status and stays retryable."""

    def __init__(self, message: str, *, timeout: bool = False, status: int | None = None,
                 retry_after: float | None = None):
        super().__init__(message)
        self.timeout = timeout
        self.status = status
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    """Parse an HTTP Retry-After header (seconds or IMF-fixdate) into seconds."""
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        secs = float(raw)
        return secs if secs > 0 else None
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        delta = dt.timestamp() - time.time()
        return delta if delta > 0 else None
    except (TypeError, ValueError):
        return None


def model_timeouts(model: dict, settings: dict) -> tuple[float, float]:
    """Return (first_token_timeout_s, idle_timeout_s), honoring per-model overrides."""
    ft = model.get("first_token_timeout_s")
    it = model.get("idle_timeout_s")
    first_to = float(ft) if ft is not None and float(ft) > 0 else float(settings["first_token_timeout_s"])
    idle_to = float(it) if it is not None and float(it) > 0 else float(settings["idle_timeout_s"])
    return first_to, idle_to


def resolve_api_key(model: dict) -> str:
    if model.get("api_key"):
        return model["api_key"]
    env = model.get("api_key_env")
    return os.environ.get(env, "") if env else ""


def effort_body(model: dict) -> dict[str, Any] | None:
    """The thinking-strength field for this model: {"<param>": <typed value>}.

    The panel stores both as strings; true/false become JSON booleans and whole
    numbers become integers, so `enable_thinking: false` and
    `reasoning_budget: 0` reach the provider in the shape it expects. No
    parameter (or an empty value) means the field is not sent at all.
    """
    param = (model.get("effort_param") or "").strip()
    value = model.get("effort_value")
    if not param or value in (None, ""):
        return None
    text = str(value).strip()
    if text.lower() == "true":
        return {param: True}
    if text.lower() == "false":
        return {param: False}
    if text.lstrip("-").isdigit():
        return {param: int(text)}
    return {param: text}


def estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 ASCII chars per token, ~1 token per non-ASCII char."""
    if not text:
        return 0
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    return ascii_chars // 4 + (len(text) - ascii_chars) + 1


def _text_of(content: Any) -> str:
    """The text of a message's content: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def estimate_message_tokens(messages: list[dict], images: Any = None, vision: bool = False) -> int:
    """Rough token count of a history. The images a message carries (`_images`)
    count as what the model will get (ADR 0053): the image itself, the OpenAI
    way, when `vision` is set and the turn's image switch is on; a placeholder
    line otherwise. `images` is the turn's `attachments.TurnImages`."""
    total = 0
    for m in messages:
        total += 4 + estimate_tokens(_text_of(m.get("content")))
        total += estimate_tokens(m.get("reasoning_content") or "")
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            total += 8 + estimate_tokens(fn.get("name", "")) + estimate_tokens(fn.get("arguments", ""))
        for image_id in m.get("_images") or []:
            total += images.tokens(image_id, vision) if images is not None else 25
    return total


def _json_object_text(text: Any) -> bool:
    if not isinstance(text, str):
        return False
    try:
        return isinstance(json.loads(text), dict)
    except ValueError:
        return False


def wire_messages(messages: list[dict], model: dict | int, images: Any = None) -> list[dict]:
    """Strip private keys before sending.

    `reasoning_content` is only replayed to the model that produced it: some
    providers require it back on tool-call turns, others reject unknown fields.

    A tool call whose arguments are not a JSON object (a model that wrote
    broken JSON, or an empty string for "no arguments") goes out as `{}`.
    Such a call never ran (its tool result says why), but providers that
    validate the history (vLLM-style servers) refuse the whole request with
    HTTP 400 on it, and since every later turn replays it, the conversation
    would be stuck for good. The stored history keeps what the model wrote.

    Images (ADR 0053): a message carries its images as `_images`, a list of
    ids, and nothing else in the history changes with them. Here they are
    expanded for the model at hand. With the turn's image switch on and a
    vision model, a user message's content becomes text followed by the
    images, each after a line `[image #<id> WxH]` naming it; a tool message cannot hold images, so it says where they are and
    one user message after the run of tool results carries them. Any other
    model, or the switch off, gets a placeholder line per image instead.
    `images` is the turn's `attachments.TurnImages`; None means no images
    can be shown, only placeholders.
    """
    from . import attachments  # images only; keeps this module's imports light

    model_id = model["id"] if isinstance(model, dict) else model
    vision = images is not None and images.sees(model if isinstance(model, dict) else None)
    out: list[dict] = []
    call_names: dict[str, str] = {}
    pending: list[tuple[str, list[str]]] = []  # tool images waiting for the end of the tool results

    def placeholder(image_id: str) -> str:
        if images is None:  # no turn: just say an image was there
            return attachments.placeholder(image_id)
        return images.placeholder(image_id, vision)

    def captioned(parts: list[dict], image_id: str) -> None:
        # The caption stays even when the file has gone: the text sent never
        # depends on the file, so the prompt cache holds (view_image says it is gone).
        parts.append({"type": "text", "text": images.label(image_id)})
        url = images.data_url(image_id)
        if url:
            parts.append({"type": "image_url", "image_url": {"url": url}})

    def flush() -> None:
        parts: list[dict] = []
        for name, ids in pending:
            parts.append({"type": "text", "text": f"Images returned by the tool {name}:"})
            for image_id in ids:
                captioned(parts, image_id)
        pending.clear()
        if parts:
            out.append({"role": "user", "content": parts})

    for m in messages:
        if m.get("role") != "tool" and pending:
            flush()
        w = {k: v for k, v in m.items() if not k.startswith("_")}
        if "reasoning_content" in w and m.get("_model_id") != model_id:
            del w["reasoning_content"]
        if w.get("tool_calls"):
            calls = []
            for tc in w["tool_calls"]:
                fn = tc.get("function") or {}
                if not _json_object_text(fn.get("arguments")):
                    tc = {**tc, "function": {**fn, "arguments": "{}"}}
                calls.append(tc)
                call_names[tc.get("id", "")] = fn.get("name", "")
            w["tool_calls"] = calls
        ids = [i for i in (m.get("_images") or []) if isinstance(i, str)]
        if ids:
            text = _text_of(w.get("content"))
            if w.get("role") == "user" and vision:
                # each image is named by a caption before it, so the model
                # knows its id for view_image (ADR 0053)
                parts = [{"type": "text", "text": text}] if text else []
                for image_id in ids:
                    captioned(parts, image_id)
                w["content"] = parts
            elif w.get("role") == "tool" and vision:
                lines = [images.placeholder(i, True) for i in ids]
                w["content"] = "\n".join([text, *lines]) if text else "\n".join(lines)
                pending.append((call_names.get(m.get("tool_call_id", ""), "tool"), ids))
            else:
                lines = [placeholder(i) for i in ids]
                w["content"] = "\n".join([text, *lines]) if text else "\n".join(lines)
        out.append(w)
    if pending:
        flush()
    return out


async def chat(
    model: dict,
    messages: list[dict],
    tools: list[dict] | None = None,
    *,
    idle_timeout: float = 10.0,
    first_token_timeout: float | None = None,
    tool_choice: str | None = None,
    max_tokens: int | None = None,
    client: httpx.AsyncClient | None = None,
    on_delta: Callable[[str, str], None] | None = None,
    session_id: str | None = None,
    images: Any = None,
) -> dict[str, Any]:
    """Run one streaming chat completion.

    `session_id` names the conversation the call belongs to. It goes out as a
    request header so a provider can route the calls of one conversation to the
    same place and reuse its prompt cache; OpenCode Go refuses a request
    without it (MissingSessionID). A call that belongs to no conversation
    (the panel's model test) gets an id of its own.

    `images` is the turn's `attachments.TurnImages`: how the images the
    history carries are sent to this model (see `wire_messages`).

    Returns {"message": assistant message, "usage": {...} | None, "finish_reason": str | None}.
    """
    wire = wire_messages(messages, model, images)
    strategy = resolve_cache_strategy(model)
    req_tools = tools
    if strategy == "anthropic":
        wire, req_tools = apply_anthropic_cache_breakpoints(wire, tools)
    body: dict[str, Any] = {
        "model": model["model"],
        "messages": wire,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if strategy == "openai_key" and session_id:
        body["prompt_cache_key"] = session_id
    if req_tools:
        body["tools"] = req_tools
        if tool_choice:
            body["tool_choice"] = tool_choice
    limit = max_tokens or model.get("max_output_tokens")
    if limit:
        body["max_tokens"] = int(limit)
    extra = effort_body(model)
    if extra:
        body.update(extra)

    headers = {
        "Content-Type": "application/json",
        # Its own name and version, not an HTTP library's: providers that watch
        # for coding-agent traffic ask for exactly that.
        "User-Agent": f"mrouteagent/{__version__}",
        SESSION_HEADER: session_id or f"mrouteagent-{uuid.uuid4().hex}",
    }
    key = resolve_api_key(model)
    if key:
        headers["Authorization"] = f"Bearer {key}"

    url = model["base_url"].rstrip("/") + "/chat/completions"
    # Two different waits: a model may think for a long time before its first
    # token (large prompts, reasoning models, cold local models), but once it
    # is producing output a long silence means the stream is dead. Total
    # generation time is unbounded.
    first_timeout = float(first_token_timeout or idle_timeout)
    timeout = httpx.Timeout(connect=min(first_timeout, 30.0), read=first_timeout, write=30.0, pool=30.0)

    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict] = {}
    usage = None
    finish_reason = None
    response_id = ""  # the completion's id: a gateway such as Magpie logs it (ADR 0105)
    started = time.monotonic()
    first_token: float | None = None  # when the model started producing output

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient()
    try:
        async with client.stream("POST", url, json=body, headers=headers, timeout=timeout) as resp:
            if resp.status_code != 200:
                text = (await resp.aread()).decode("utf-8", "replace")
                retry_after = parse_retry_after(resp.headers.get("retry-after"))
                raise LLMError(f"HTTP {resp.status_code}: {text[:500]}", status=resp.status_code,
                               retry_after=retry_after)
            lines = resp.aiter_lines().__aiter__()
            while True:
                if first_token is None:
                    budget = first_timeout - (time.monotonic() - started)
                else:
                    budget = idle_timeout
                try:
                    line = await asyncio.wait_for(lines.__anext__(), max(budget, 0.001))
                except StopAsyncIteration:
                    break
                except asyncio.TimeoutError:
                    if first_token is None:
                        raise LLMError(f"no first token within {first_timeout:g}s", timeout=True) from None
                    raise LLMError(f"stream went silent for {idle_timeout:g}s", timeout=True) from None
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data)
                except ValueError:
                    continue
                if chunk.get("error"):
                    raise LLMError(f"error in stream: {json.dumps(chunk['error'], ensure_ascii=False)[:500]}")
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if not response_id and isinstance(chunk.get("id"), str):
                    response_id = chunk["id"]
                for choice in chunk.get("choices") or []:
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}
                    if first_token is None and (delta.get("content") or delta.get("reasoning_content")
                                                or delta.get("tool_calls")):
                        first_token = time.monotonic()
                    if delta.get("content"):
                        content.append(delta["content"])
                        if on_delta:
                            on_delta("content", delta["content"])
                    if delta.get("reasoning_content"):
                        reasoning.append(delta["reasoning_content"])
                        if on_delta:
                            on_delta("reasoning", delta["reasoning_content"])
                    for tc in delta.get("tool_calls") or []:
                        slot = calls.setdefault(
                            tc.get("index", 0),
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc.get("id"):
                            slot["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]
    except httpx.TimeoutException as e:
        raise LLMError(f"no response within {first_timeout:g}s ({type(e).__name__})", timeout=True) from e
    except httpx.HTTPError as e:
        raise LLMError(f"network error: {type(e).__name__}: {e}") from e
    finally:
        if own_client:
            await client.aclose()

    tool_calls = [calls[i] for i in sorted(calls) if calls[i]["function"]["name"]]
    for n, tc in enumerate(tool_calls):
        if not tc["id"]:
            tc["id"] = f"call_{n}"
    text = "".join(content)
    if not text.strip() and not tool_calls:
        raise LLMError("empty response: no content and no tool calls")

    message: dict[str, Any] = {"role": "assistant", "content": text, "_model_id": model["id"]}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = tool_calls
    ended = time.monotonic()
    total_ms = (ended - started) * 1000
    gen_ms = (ended - first_token) * 1000 if first_token is not None else 0.0
    # Output speed is output tokens over the time spent generating them, i.e.
    # from the first token on. A provider that sends the whole reply in one
    # burst leaves no usable generation time, so the whole call is used instead.
    basis_ms = gen_ms if gen_ms >= 200 else total_ms
    if usage and usage.get("completion_tokens"):
        out_tokens, estimated = int(usage["completion_tokens"]), False
    else:
        out_tokens = estimate_message_tokens([message]) - 4
        estimated = True
    timing = {
        "ttft_ms": int((first_token - started) * 1000) if first_token is not None else None,
        "gen_ms": int(basis_ms),
        "out_tokens": out_tokens,
        "tokens_per_s": round(out_tokens / (basis_ms / 1000), 1) if basis_ms > 0 else None,
        "estimated": estimated,  # the provider reported no usage; tokens were estimated from the text
    }
    return {"message": message, "usage": usage, "finish_reason": finish_reason, "timing": timing,
            "id": response_id}
