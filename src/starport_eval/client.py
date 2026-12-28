"""Async OpenAI-compatible HTTP/SSE client tailored for Starport, Nebula, and XEngine."""

from __future__ import annotations

import json
import ssl
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

STARPORT_BODY_LIMIT_BYTES = 4 * 1024 * 1024


def normalize_api_base(url: str) -> str:
    cleaned = url.rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned
    return f"{cleaned}/v1"


def resolve_api_key(api_key: str | None = None, key_file: Path | None = None) -> str | None:
    if api_key:
        return api_key.strip()
    if key_file is not None:
        return key_file.read_text(encoding="utf-8").strip()
    return None


def extract_cached_tokens(usage: dict[str, Any] | None) -> tuple[int | None, bool]:
    """Return (cached_tokens, was_explicitly_reported) from an OpenAI usage object."""
    if not isinstance(usage, dict):
        return None, False
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict) and "cached_tokens" in details and details["cached_tokens"] is not None:
        return int(details["cached_tokens"]), True
    for key in ("prompt_cache_hit_tokens", "cache_read_input_tokens", "cached_tokens"):
        if key in usage and usage[key] is not None:
            return int(usage[key]), True
    return None, False


@dataclass
class ToolCallRecord:
    id: str
    name: str
    arguments_raw: str
    arguments_parsed: dict[str, Any] | None = None
    json_valid: bool = False


@dataclass
class ChatTurnResult:
    status_code: int
    ok: bool
    stream: bool
    model_requested: str
    model_returned: str | None
    content: str
    reasoning_content: str
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    cached_tokens_reported: bool = False
    ttft_ms: float | None = None
    first_tool_ms: float | None = None
    tpot_ms: float | None = None
    itl_ms: list[float] = field(default_factory=list)
    interactivity_tok_s: float | None = None
    elapsed_ms: float = 0.0
    request_bytes: int = 0
    done_seen: bool = False
    sse_error: str | None = None
    error: str | None = None
    token_events: int = 0


class StarportClient:
    """Reusable async OpenAI-compatible client with TLS CA support and SSE timing."""

    def __init__(
        self,
        base_url: str,
        api_key: str | None = None,
        ca_file: Path | None = None,
        insecure: bool = False,
        timeout_s: float = 300.0,
        max_connections: int = 128,
        disable_thinking: bool = False,
    ) -> None:
        self.base_url = normalize_api_base(base_url)
        self.disable_thinking = disable_thinking
        self.api_key = api_key
        self.ca_file = ca_file
        self.insecure = insecure
        self.timeout_s = timeout_s

        verify: bool | ssl.SSLContext = True
        if insecure:
            verify = False
        elif ca_file is not None:
            ctx = ssl.create_default_context(cafile=str(ca_file))
            verify = ctx

        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
        )
        timeout = httpx.Timeout(connect=10.0, read=timeout_s, write=30.0, pool=30.0)
        self._client = httpx.AsyncClient(
            verify=verify,
            limits=limits,
            timeout=timeout,
            trust_env=False,
        )

    async def __aenter__(self) -> StarportClient:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, include_auth: bool = True) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if include_auth and self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def list_models(self, include_auth: bool = True) -> tuple[int, dict[str, Any] | None, str | None]:
        url = f"{self.base_url}/models"
        try:
            resp = await self._client.get(url, headers=self._headers(include_auth=include_auth))
        except Exception as exc:
            return 0, None, str(exc)
        if resp.status_code != 200:
            return resp.status_code, None, resp.text[:400]
        try:
            return resp.status_code, resp.json(), None
        except Exception as exc:
            return resp.status_code, None, f"invalid JSON: {exc}"

    async def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        stream: bool = True,
        temperature: float | None = 0.0,
        max_tokens: int | None = 256,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatTurnResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if extra_body:
            payload.update(extra_body)
        if self.disable_thinking:
            payload["chat_template_kwargs"] = {**(payload.get("chat_template_kwargs") or {}), "enable_thinking": False}

        raw_body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request_bytes = len(raw_body)
        url = f"{self.base_url}/chat/completions"

        t0 = time.perf_counter()
        if not stream:
            return await self._chat_non_stream(url, raw_body, request_bytes, model, t0)
        return await self._chat_stream(url, raw_body, request_bytes, model, t0)

    async def _chat_non_stream(
        self,
        url: str,
        raw_body: bytes,
        request_bytes: int,
        model: str,
        t0: float,
    ) -> ChatTurnResult:
        try:
            resp = await self._client.post(url, headers=self._headers(), content=raw_body)
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ChatTurnResult(
                status_code=0,
                ok=False,
                stream=False,
                model_requested=model,
                model_returned=None,
                content="",
                reasoning_content="",
                elapsed_ms=elapsed_ms,
                request_bytes=request_bytes,
                error=str(exc),
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != 200:
            return ChatTurnResult(
                status_code=resp.status_code,
                ok=False,
                stream=False,
                model_requested=model,
                model_returned=None,
                content="",
                reasoning_content="",
                elapsed_ms=elapsed_ms,
                request_bytes=request_bytes,
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
        try:
            data = resp.json()
        except Exception as exc:
            return ChatTurnResult(
                status_code=resp.status_code,
                ok=False,
                stream=False,
                model_requested=model,
                model_returned=None,
                content="",
                reasoning_content="",
                elapsed_ms=elapsed_ms,
                request_bytes=request_bytes,
                error=f"Invalid JSON: {exc}",
            )

        choices = data.get("choices") or []
        first = choices[0] if choices else {}
        msg = first.get("message") or {}
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        finish_reason = first.get("finish_reason")
        tool_calls = _parse_final_tool_calls(msg.get("tool_calls") or [])
        usage = data.get("usage") or {}
        cached_tokens, cached_reported = extract_cached_tokens(usage)
        prompt_tokens = _opt_int(usage.get("prompt_tokens"))
        completion_tokens = _opt_int(usage.get("completion_tokens"))
        total_tokens = _opt_int(usage.get("total_tokens"))
        return ChatTurnResult(
            status_code=200,
            ok=True,
            stream=False,
            model_requested=model,
            model_returned=data.get("model"),
            content=content,
            reasoning_content=reasoning,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            cached_tokens_reported=cached_reported,
            elapsed_ms=elapsed_ms,
            request_bytes=request_bytes,
            done_seen=True,
        )

    async def _chat_stream(
        self,
        url: str,
        raw_body: bytes,
        request_bytes: int,
        model: str,
        t0: float,
    ) -> ChatTurnResult:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tc_acc: dict[int, dict[str, str]] = {}
        first_tool_ms: float | None = None
        finish_reason: str | None = None
        model_returned: str | None = None
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None
        cached_tokens: int | None = None
        cached_reported = False
        done_seen = False
        sse_error: str | None = None

        first_token_at: float | None = None
        last_token_at: float | None = None
        itl_ms: list[float] = []
        token_events = 0

        try:
            async with self._client.stream(
                "POST", url, headers=self._headers(), content=raw_body
            ) as resp:
                if resp.status_code != 200:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    return ChatTurnResult(
                        status_code=resp.status_code,
                        ok=False,
                        stream=True,
                        model_requested=model,
                        model_returned=None,
                        content="",
                        reasoning_content="",
                        elapsed_ms=elapsed_ms,
                        request_bytes=request_bytes,
                        error=f"HTTP {resp.status_code}: {body[:300]}",
                    )

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if not payload_str:
                        continue
                    if payload_str == "[DONE]":
                        done_seen = True
                        break
                    try:
                        frame = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue

                    if "error" in frame and frame["error"]:
                        err_obj = frame["error"]
                        sse_error = (
                            err_obj.get("message")
                            if isinstance(err_obj, dict)
                            else str(err_obj)
                        )
                        continue

                    if frame.get("model"):
                        model_returned = frame["model"]

                    usage = frame.get("usage")
                    if isinstance(usage, dict):
                        prompt_tokens = _opt_int(usage.get("prompt_tokens")) or prompt_tokens
                        completion_tokens = (
                            _opt_int(usage.get("completion_tokens")) or completion_tokens
                        )
                        total_tokens = _opt_int(usage.get("total_tokens")) or total_tokens
                        c_tok, c_rep = extract_cached_tokens(usage)
                        if c_rep:
                            cached_tokens = c_tok
                            cached_reported = True

                    choices = frame.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    if choice.get("finish_reason"):
                        finish_reason = choice["finish_reason"]
                    delta = choice.get("delta") or {}

                    has_token = False
                    c_delta = delta.get("content")
                    if isinstance(c_delta, str) and c_delta:
                        content_parts.append(c_delta)
                        has_token = True

                    r_delta = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(r_delta, str) and r_delta:
                        reasoning_parts.append(r_delta)
                        has_token = True

                    tc_deltas = delta.get("tool_calls")
                    if isinstance(tc_deltas, list) and tc_deltas:
                        for tc in tc_deltas:
                            idx = int(tc.get("index", 0))
                            slot = tc_acc.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if first_tool_ms is None and (fn.get("name") or fn.get("arguments")):
                                first_tool_ms = (time.perf_counter() - t0) * 1000.0
                            if fn.get("name"):
                                slot["name"] += str(fn["name"])
                                has_token = True
                            if fn.get("arguments"):
                                slot["arguments"] += str(fn["arguments"])
                                has_token = True

                    if has_token:
                        now = time.perf_counter()
                        token_events += 1
                        if first_token_at is None:
                            first_token_at = now
                        elif last_token_at is not None:
                            itl_ms.append((now - last_token_at) * 1000.0)
                        last_token_at = now

        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return ChatTurnResult(
                status_code=0,
                ok=False,
                stream=True,
                model_requested=model,
                model_returned=model_returned,
                content="".join(content_parts),
                reasoning_content="".join(reasoning_parts),
                elapsed_ms=elapsed_ms,
                request_bytes=request_bytes,
                done_seen=done_seen,
                sse_error=sse_error,
                error=str(exc),
                token_events=token_events,
            )

        end_t = time.perf_counter()
        elapsed_ms = (end_t - t0) * 1000.0
        ttft_ms = (first_token_at - t0) * 1000.0 if first_token_at is not None else None

        decode_tokens = 0
        if completion_tokens is not None and completion_tokens > 1:
            decode_tokens = completion_tokens - 1
        elif token_events > 1:
            decode_tokens = token_events - 1

        tpot_ms: float | None = None
        interactivity_tok_s: float | None = None
        if first_token_at is not None and decode_tokens > 0:
            decode_end = last_token_at if last_token_at is not None else end_t
            decode_ms = max(0.0, (decode_end - first_token_at) * 1000.0)
            if decode_ms > 0:
                tpot_ms = decode_ms / decode_tokens
                interactivity_tok_s = 1000.0 / tpot_ms

        tool_calls = _finalize_stream_tool_calls(tc_acc)
        ok = done_seen and sse_error is None
        err = sse_error or (None if done_seen else "Stream ended without [DONE]")
        return ChatTurnResult(
            status_code=200 if ok else 502,
            ok=ok,
            stream=True,
            model_requested=model,
            model_returned=model_returned,
            content="".join(content_parts),
            reasoning_content="".join(reasoning_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            cached_tokens_reported=cached_reported,
            ttft_ms=ttft_ms,
            first_tool_ms=first_tool_ms,
            tpot_ms=tpot_ms,
            itl_ms=itl_ms,
            interactivity_tok_s=interactivity_tok_s,
            elapsed_ms=elapsed_ms,
            request_bytes=request_bytes,
            done_seen=done_seen,
            sse_error=sse_error,
            error=err,
            token_events=token_events,
        )


def _opt_int(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _parse_final_tool_calls(raw_calls: list[dict[str, Any]]) -> list[ToolCallRecord]:
    out: list[ToolCallRecord] = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            raw_str = json.dumps(raw_args)
            parsed: dict[str, Any] | None = raw_args
            valid = True
        else:
            raw_str = str(raw_args or "")
            try:
                loaded = json.loads(raw_str)
                parsed = loaded if isinstance(loaded, dict) else {"_value": loaded}
                valid = True
            except json.JSONDecodeError:
                parsed = None
                valid = False
        out.append(
            ToolCallRecord(
                id=str(tc.get("id") or ""),
                name=str(fn.get("name") or ""),
                arguments_raw=raw_str,
                arguments_parsed=parsed,
                json_valid=valid,
            )
        )
    return out


def _finalize_stream_tool_calls(tc_acc: dict[int, dict[str, str]]) -> list[ToolCallRecord]:
    out: list[ToolCallRecord] = []
    for idx in sorted(tc_acc):
        slot = tc_acc[idx]
        raw_str = slot["arguments"]
        try:
            loaded = json.loads(raw_str)
            parsed = loaded if isinstance(loaded, dict) else {"_value": loaded}
            valid = True
        except json.JSONDecodeError:
            parsed = None
            valid = False
        out.append(
            ToolCallRecord(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments_raw=raw_str,
                arguments_parsed=parsed,
                json_valid=valid,
            )
        )
    return out
