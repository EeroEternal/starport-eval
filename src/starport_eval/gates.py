"""Fail-stop contract, agent-API readiness, needle+APC, and Starport observe gates."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

from starport_eval.client import StarportClient
from starport_eval.schema import GateCheckResult, GateSuiteResult


def query_starport_observe(
    starport_bin: Path, gateway_dir: Path, after: int = 0, *, last_only: bool = False,
) -> list[dict[str, Any]]:
    rows = []
    for _ in range(100):
        page = _observe_page(starport_bin, gateway_dir, after)
        for row in page:
            if row["id"] != after + 1:
                raise ValueError("non-contiguous Starport observation cursor")
            after += 1
        if last_only:
            rows = page[-1:] or rows
        else:
            rows.extend(page)
        if len(page) < 10000:
            return rows
    raise ValueError("observation budget exhausted, use an isolated benchmark database")


def _observe_page(
    starport_bin: Path,
    gateway_dir: Path,
    after: int = 0,
) -> list[dict[str, Any]]:
    """Run `starport observe --after <cursor>` in the gateway directory and parse JSONL."""
    proc = subprocess.run(
        [str(starport_bin), "observe", "--after", str(after)],
        cwd=str(gateway_dir),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def summarize_observe_rows(
    rows: list[dict[str, Any]],
    expected_requests: int | None = None,
    expected_prompt_tokens: int | None = None,
    expected_completion_tokens: int | None = None,
    expected_status_200: int | None = None,
) -> dict[str, Any]:
    schema_ok = all(r.get("schema") == "starport.v1" for r in rows)
    status_200 = sum(1 for r in rows if r.get("status") == 200)
    missing_usage = sum(
        1 for r in rows if r.get("status") == 200 and (r.get("prompt") is None or r.get("completion") is None)
    )
    failed = [r for r in rows if r.get("status") != 200]
    prompt_sum = sum(int(r.get("prompt") or 0) for r in rows if r.get("status") == 200)
    completion_sum = sum(int(r.get("completion") or 0) for r in rows if r.get("status") == 200)
    replicas = sorted({str(r.get("replica")) for r in rows if r.get("replica")})
    last_id = max((int(r["id"]) for r in rows), default=0)

    audit: dict[str, Any] = {
        "rows": len(rows),
        "last_id": last_id,
        "schema_v1_valid": schema_ok,
        "status_200_rows": status_200,
        "missing_usage_rows": missing_usage,
        "observed_prompt_tokens": prompt_sum,
        "observed_completion_tokens": completion_sum,
        "non_200_prompt_tokens": sum(int(r.get("prompt") or 0) for r in failed),
        "non_200_completion_tokens": sum(int(r.get("completion") or 0) for r in failed),
        "replicas_seen": replicas,
        "parity_ok": schema_ok and missing_usage == 0 and status_200 == (len(rows) if expected_status_200 is None else expected_status_200),
    }
    if expected_requests is not None:
        audit["expected_requests"] = expected_requests
        audit["request_count_match"] = len(rows) == expected_requests
        unobserved = expected_requests - len(rows)
        audit["unobserved"] = unobserved
        failure_budget = expected_requests - expected_status_200 if expected_status_200 is not None else 0
        audit["parity_ok"] = audit["parity_ok"] and 0 <= unobserved <= failure_budget
    if expected_prompt_tokens is not None:
        audit["expected_prompt_tokens"] = expected_prompt_tokens
        audit["prompt_token_delta"] = prompt_sum - expected_prompt_tokens
        audit["parity_ok"] = audit["parity_ok"] and prompt_sum == expected_prompt_tokens
    if expected_completion_tokens is not None:
        audit["expected_completion_tokens"] = expected_completion_tokens
        audit["completion_token_delta"] = completion_sum - expected_completion_tokens
        audit["parity_ok"] = audit["parity_ok"] and completion_sum == expected_completion_tokens
    return audit


def _build_haystack(target_tokens: int, needle: str, run_nonce: str, field: str = "release verification passkey") -> str:
    # Approximate 1.35 tokens per word; deterministic, neutral technical prose.
    target_words = max(120, int(target_tokens / 1.35))
    filler_sentence = (
        "Telemetry archive segment records steady queue depth, deterministic scheduling, "
        "bounded worker pools, and monotonic checkpoint offsets across replicas."
    )
    filler_words = filler_sentence.split()
    chunks: list[str] = [f"[session_nonce={run_nonce}] Begin repository audit archive."]
    half = target_words // 2
    words_so_far = 8
    idx = 0
    inserted = False
    while words_so_far < target_words:
        if not inserted and words_so_far >= half:
            chunks.append(
                f"CRITICAL ARCHIVE RECORD: The active {field} is {needle}."
            )
            inserted = True
            words_so_far += 12
            continue
        chunks.append(f"[block-{idx:04d}] {filler_sentence}")
        idx += 1
        words_so_far += len(filler_words) + 1
    if not inserted:
        chunks.append(
            f"CRITICAL ARCHIVE RECORD: The active {field} is {needle}."
        )
    return "\n".join(chunks)


async def run_gate_suite(
    client: StarportClient,
    *,
    model: str,
    expected_owner: str | None = "starport",
    require_auth: bool = True,
    needle_tokens: int = 3072,
    needle_output_tokens: int = 64,
    needle_kind: str = "passkey",
    check_tool_calls: bool = True,
    starport_bin: Path | None = None,
    starport_gateway_dir: Path | None = None,
) -> GateSuiteResult:
    suite_t0 = time.perf_counter()
    checks: list[GateCheckResult] = []
    client_requests = 0
    client_prompt_tokens = 0
    client_completion_tokens = 0

    observe_cursor = 0
    if starport_bin and starport_gateway_dir:
        existing = query_starport_observe(starport_bin, starport_gateway_dir, after=0, last_only=True)
        observe_cursor = max((int(r["id"]) for r in existing), default=0)

    # 1. Unauthenticated rejection
    if require_auth:
        t0 = time.perf_counter()
        status, _, err = await client.list_models(include_auth=False)
        elapsed = (time.perf_counter() - t0) * 1000.0
        ok = status == 401
        checks.append(
            GateCheckResult(
                name="auth_rejects_unauthenticated",
                passed=ok,
                detail=f"GET /v1/models without key returned HTTP {status}"
                + (f" ({err})" if err and not ok else ""),
                elapsed_ms=round(elapsed, 2),
                metrics={"http_status": status},
            )
        )

    # 2. Catalog + model identity
    t0 = time.perf_counter()
    status, body, err = await client.list_models(include_auth=True)
    elapsed = (time.perf_counter() - t0) * 1000.0
    rows = (body or {}).get("data") or []
    matched = [r for r in rows if r.get("id") == model]
    owner_ok = True
    actual_owner = matched[0].get("owned_by") if matched else None
    if expected_owner is not None:
        owner_ok = actual_owner == expected_owner
    catalog_ok = status == 200 and bool(matched) and owner_ok
    checks.append(
        GateCheckResult(
            name="model_catalog_identity",
            passed=catalog_ok,
            detail=(
                f"model={model} owned_by={actual_owner}"
                if catalog_ok
                else f"HTTP {status}, matched={bool(matched)}, owned_by={actual_owner} (expected {expected_owner}), err={err}"
            ),
            elapsed_ms=round(elapsed, 2),
            metrics={"http_status": status, "catalog_size": len(rows), "owned_by": actual_owner},
        )
    )
    if not catalog_ok:
        return GateSuiteResult(
            passed=False,
            checks=checks,
            elapsed_ms=round((time.perf_counter() - suite_t0) * 1000.0, 2),
        )

    # 3. Non-streaming arithmetic + usage
    res_json = await client.chat_completion(
        model=model,
        messages=[{"role": "user", "content": "What is 17 + 25? Reply only with the integer."}],
        stream=False,
        temperature=0.0,
        max_tokens=64,
    )
    client_requests += 1
    client_prompt_tokens += res_json.prompt_tokens or 0
    client_completion_tokens += res_json.completion_tokens or 0
    ans_json = res_json.content.strip()
    json_ok = (
        res_json.ok
        and res_json.model_returned == model
        and ans_json == "42"
        and (res_json.prompt_tokens or 0) > 0
        and (res_json.completion_tokens or 0) > 0
    )
    checks.append(
        GateCheckResult(
            name="non_stream_json_and_usage",
            passed=json_ok,
            detail=(
                f"answer={ans_json!r}, prompt={res_json.prompt_tokens}, completion={res_json.completion_tokens}"
                if json_ok
                else f"ok={res_json.ok}, model={res_json.model_returned}, answer={ans_json.strip()[:60]!r}, err={res_json.error}"
            ),
            elapsed_ms=round(res_json.elapsed_ms, 2),
            metrics={
                "prompt_tokens": res_json.prompt_tokens,
                "completion_tokens": res_json.completion_tokens,
            },
        )
    )

    # 4. Streaming SSE + usage injection + [DONE]
    res_sse = await client.chat_completion(
        model=model,
        messages=[{"role": "user", "content": "What is 6 * 7? Reply only with the integer."}],
        stream=True,
        temperature=0.0,
        max_tokens=64,
    )
    client_requests += 1
    client_prompt_tokens += res_sse.prompt_tokens or 0
    client_completion_tokens += res_sse.completion_tokens or 0
    ans_sse = res_sse.content.strip()
    sse_ok = (
        res_sse.ok
        and res_sse.done_seen
        and res_sse.sse_error is None
        and res_sse.model_returned == model
        and ans_sse == "42"
        and (res_sse.prompt_tokens or 0) > 0
        and (res_sse.completion_tokens or 0) > 0
    )
    checks.append(
        GateCheckResult(
            name="stream_sse_usage_and_done",
            passed=sse_ok,
            detail=(
                f"answer={ans_sse!r}, ttft={res_sse.ttft_ms:.1f}ms, prompt={res_sse.prompt_tokens}, completion={res_sse.completion_tokens}"
                if sse_ok and res_sse.ttft_ms is not None
                else f"ok={res_sse.ok}, done={res_sse.done_seen}, answer={ans_sse[:60]!r}, usage=({res_sse.prompt_tokens},{res_sse.completion_tokens}), err={res_sse.error}"
            ),
            elapsed_ms=round(res_sse.elapsed_ms, 2),
            metrics={
                "ttft_ms": round(res_sse.ttft_ms, 2) if res_sse.ttft_ms is not None else None,
                "tpot_ms": round(res_sse.tpot_ms, 2) if res_sse.tpot_ms is not None else None,
                "prompt_tokens": res_sse.prompt_tokens,
                "completion_tokens": res_sse.completion_tokens,
            },
        )
    )

    # 5. Agent Tool-Call Streaming Round-Trip (critical for dsh / pi / coding agents)
    if check_tool_calls:
        secret_token = "SP-BUILD-9471"
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_build_token",
                    "description": "Retrieve the verification build token for a given component name.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "component": {
                                "type": "string",
                                "description": "Component name to inspect.",
                            }
                        },
                        "required": ["component"],
                    },
                },
            }
        ]
        turn1_msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are a precise assistant. Always call the provided tool when asked for a build token.",
            },
            {
                "role": "user",
                "content": "Call get_build_token for component 'starport-gateway' and then reply with the exact token.",
            },
        ]
        tc_t1 = await client.chat_completion(
            model=model,
            messages=turn1_msgs,
            stream=True,
            temperature=0.0,
            max_tokens=256,
            tools=tools,
            tool_choice="auto",
        )
        client_requests += 1
        client_prompt_tokens += tc_t1.prompt_tokens or 0
        client_completion_tokens += tc_t1.completion_tokens or 0

        t1_valid = (
            tc_t1.ok
            and len(tc_t1.tool_calls) == 1
            and tc_t1.finish_reason == "tool_calls"
            and bool(tc_t1.tool_calls[0].id)
            and tc_t1.tool_calls[0].name == "get_build_token"
            and tc_t1.tool_calls[0].json_valid
            and (tc_t1.tool_calls[0].arguments_parsed or {}).get("component") == "starport-gateway"
        )
        if t1_valid:
            call = tc_t1.tool_calls[0]
            turn2_msgs = [
                *turn1_msgs,
                {
                    "role": "assistant",
                    "content": tc_t1.content or None,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments_raw,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps({"component": "starport-gateway", "token": secret_token}),
                },
            ]
            tc_t2 = await client.chat_completion(
                model=model,
                messages=turn2_msgs,
                stream=True,
                temperature=0.0,
                max_tokens=128,
                tools=tools,
            )
            client_requests += 1
            client_prompt_tokens += tc_t2.prompt_tokens or 0
            client_completion_tokens += tc_t2.completion_tokens or 0
            tc_ok = tc_t2.ok and secret_token in tc_t2.content
            detail = (
                f"tool={call.name}({call.arguments_raw}) -> final={tc_t2.content.strip()[:60]!r}"
                if tc_ok
                else f"turn2 failed: ok={tc_t2.ok}, content={tc_t2.content[:80]!r}, err={tc_t2.error}"
            )
            elapsed_tc = tc_t1.elapsed_ms + tc_t2.elapsed_ms
        else:
            tc_ok = False
            detail = (
                f"turn1 tool_call invalid: ok={tc_t1.ok}, finish={tc_t1.finish_reason}, "
                f"calls={[(c.name, c.arguments_raw, c.json_valid) for c in tc_t1.tool_calls]}, err={tc_t1.error}"
            )
            elapsed_tc = tc_t1.elapsed_ms

        checks.append(
            GateCheckResult(
                name="stream_tool_call_roundtrip",
                passed=tc_ok,
                detail=detail,
                elapsed_ms=round(elapsed_tc, 2),
                metrics={
                    "tool_calls_emitted": len(tc_t1.tool_calls),
                    "first_delta_ms": tc_t1.ttft_ms,
                    "first_tool_ms": tc_t1.first_tool_ms,
                    "tool_ready_ms": tc_t1.elapsed_ms,
                },
            )
        )

    # 6. Long-context needle + warm prefix cache check
    nonce = hashlib.sha256(f"{time.time_ns()}-{model}".encode()).hexdigest()[:12]
    field = "release verification passkey" if needle_kind == "passkey" else "shipment tracking label"
    needle = f"STARPORT-{needle_kind.upper()}-{nonce[:6].upper()}"
    haystack = _build_haystack(needle_tokens, needle, nonce, field)
    needle_msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You answer questions strictly from the provided archive. Reply concisely.",
        },
        {
            "role": "user",
            "content": f"{haystack}\n\nQuestion: What is the active {field}? Reply only with the {needle_kind}.",
        },
    ]
    cold_turn = await client.chat_completion(
        model=model,
        messages=needle_msgs,
        stream=True,
        temperature=0.0,
        max_tokens=needle_output_tokens,
    )
    client_requests += 1
    client_prompt_tokens += cold_turn.prompt_tokens or 0
    client_completion_tokens += cold_turn.completion_tokens or 0

    warm_msgs = [needle_msgs[0], {
        "role": "user",
        "content": f"{haystack}\n\nRepeat the active {field} only.",
    }]
    warm_turn = await client.chat_completion(
        model=model,
        messages=warm_msgs,
        stream=True,
        temperature=0.0,
        max_tokens=needle_output_tokens,
    )
    client_requests += 1
    client_prompt_tokens += warm_turn.prompt_tokens or 0
    client_completion_tokens += warm_turn.completion_tokens or 0

    cold_hit = cold_turn.ok and needle in cold_turn.content
    warm_hit = warm_turn.ok and needle in warm_turn.content
    speedup: float | None = None
    if cold_turn.ttft_ms and warm_turn.ttft_ms and warm_turn.ttft_ms > 0:
        speedup = round(cold_turn.ttft_ms / warm_turn.ttft_ms, 2)
    needle_ok = cold_hit and warm_hit and (warm_turn.cached_tokens or 0) > 0
    checks.append(
        GateCheckResult(
            name="long_context_needle_and_prefix_reuse",
            passed=needle_ok,
            detail=(
                f"cold_ttft={cold_turn.ttft_ms:.1f}ms, warm_ttft={warm_turn.ttft_ms:.1f}ms, "
                f"speedup={speedup}x, warm_cached_tokens={warm_turn.cached_tokens}"
                if needle_ok and cold_turn.ttft_ms is not None and warm_turn.ttft_ms is not None
                else f"cold_hit={cold_hit} ({cold_turn.content[:40]!r}), warm_hit={warm_hit} ({warm_turn.content[:40]!r})"
            ),
            elapsed_ms=round(cold_turn.elapsed_ms + warm_turn.elapsed_ms, 2),
            metrics={
                "cold_ttft_ms": round(cold_turn.ttft_ms, 2) if cold_turn.ttft_ms is not None else None,
                "warm_ttft_ms": round(warm_turn.ttft_ms, 2) if warm_turn.ttft_ms is not None else None,
                "warm_cold_ttft_speedup": speedup,
                "warm_cached_tokens": warm_turn.cached_tokens,
                "cold_recalled": cold_hit,
                "needle_kind": needle_kind,
                "needle_output_tokens": needle_output_tokens,
                "warm_recalled": warm_hit,
                "cold_finish": cold_turn.finish_reason,
                "warm_finish": warm_turn.finish_reason,
                "cold_prompt_tokens": cold_turn.prompt_tokens,
                "warm_prompt_tokens": warm_turn.prompt_tokens,
            },
        )
    )

    observe_audit: dict[str, Any] | None = None
    if starport_bin and starport_gateway_dir:
        try:
            obs_rows = query_starport_observe(starport_bin, starport_gateway_dir, after=observe_cursor)
            observe_audit = summarize_observe_rows(
                obs_rows,
                expected_requests=client_requests,
                expected_prompt_tokens=client_prompt_tokens,
                expected_completion_tokens=client_completion_tokens,
            )
            checks.append(
                GateCheckResult(
                    name="starport_observe_metering_parity",
                    passed=bool(observe_audit["parity_ok"]),
                    detail=(
                        f"rows={observe_audit['rows']}/{client_requests}, "
                        f"missing_usage={observe_audit['missing_usage_rows']}, "
                        f"prompt_delta={observe_audit.get('prompt_token_delta')}, "
                        f"completion_delta={observe_audit.get('completion_token_delta')}"
                    ),
                    elapsed_ms=0.0,
                    metrics=observe_audit,
                )
            )
        except Exception as exc:
            checks.append(
                GateCheckResult(
                    name="starport_observe_metering_parity",
                    passed=False,
                    detail=f"starport observe failed: {exc}",
                    elapsed_ms=0.0,
                )
            )

    return GateSuiteResult(
        passed=all(c.passed for c in checks),
        checks=checks,
        elapsed_ms=round((time.perf_counter() - suite_t0) * 1000.0, 2),
        observe_audit=observe_audit,
    )
