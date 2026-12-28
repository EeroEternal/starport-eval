"""Unit tests for client helpers, tasks, scorecard, and comparison."""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from starport_eval.agents.base import AgentConfig
from starport_eval.agents.dsh_agent import build_dsh_patch
from starport_eval.agents.pi_agent import build_pi_models_json
from starport_eval.agentx import load_trace_specs
from starport_eval.client import extract_cached_tokens, normalize_api_base
from starport_eval.compare import compare_receipts, render_comparison_markdown, score_receipt
from starport_eval.schema import (
    AgentXPointResult,
    AgentXSuiteResult,
    EvalReceipt,
    GateCheckResult,
    GateSuiteResult,
    LatencySummary,
    TargetMetadata,
)
from starport_eval.tasks import BUILTIN_TASKS


def test_normalize_api_base() -> None:
    assert normalize_api_base("https://gw.example:8443") == "https://gw.example:8443/v1"
    assert normalize_api_base("https://gw.example:8443/v1/") == "https://gw.example:8443/v1"


def test_extract_cached_tokens_variants() -> None:
    assert extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 512}}) == (512, True)
    assert extract_cached_tokens({"prompt_cache_hit_tokens": 256}) == (256, True)
    assert extract_cached_tokens({"prompt_tokens": 1000}) == (None, False)


def test_pi_and_dsh_config_builders() -> None:
    cfg = AgentConfig(
        base_url="https://127.0.0.1:8443",
        model="qwen3-coder",
        api_key="secret-key",
    )
    pi_cfg = build_pi_models_json(cfg)
    assert pi_cfg["providers"]["starport"]["baseUrl"] == "https://127.0.0.1:8443/v1"
    assert pi_cfg["providers"]["starport"]["models"][0]["id"] == "qwen3-coder"

    dsh_patch = build_dsh_patch(cfg)
    by_id = {row["id"]: row for row in dsh_patch}
    assert by_id["llm-pi-ai"]["config"]["providers"]["starport"]["baseURL"] == "https://127.0.0.1:8443/v1"
    assert by_id["agent-default-model"]["config"] == {"provider": "starport", "model": "qwen3-coder"}
    assert by_id["session-title-llm"]["disabled"] is True


def test_builtin_tasks_fail_before_fix() -> None:
    for tid, task in BUILTIN_TASKS.items():
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            task.setup(ws)
            passed, _ = task.verify(ws)
            assert not passed, f"Task {tid} should fail before agent fixes it"


def test_load_custom_trace_specs(tmp_path: Path) -> None:
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        json.dumps(
            {
                "turns": [
                    {"input_tokens": 2048, "output_tokens": 100, "delay_s": 0.0},
                    {"input_tokens": 3500, "output_tokens": 80, "delay_s": 0.5, "subagent_branches": 2},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    sessions = load_trace_specs(trace_file)
    assert len(sessions) == 1
    assert len(sessions[0]) == 2
    assert sessions[0][0].delta_input_tokens == 2048
    assert sessions[0][1].delta_input_tokens == 3500 - 2048
    assert sessions[0][1].subagent_branches == 2


def test_scorecard_and_compare() -> None:
    lat = LatencySummary.from_values([10.0, 20.0, 30.0])
    pt_base = AgentXPointResult(
        profile="quick",
        concurrency=2,
        sessions_started=2,
        sessions_completed=2,
        total_turns=10,
        successful_turns=10,
        failed_turns=0,
        error_rate=0.0,
        status_counts={"200": 10},
        incomplete_streams=0,
        payload_limit_rejects=0,
        wall_time_s=2.0,
        ttft_all_ms=lat,
        ttft_cold_ms=LatencySummary.from_values([40.0]),
        ttft_warm_ms=LatencySummary.from_values([10.0]),
        ttft_subagent_ms=LatencySummary.from_values([12.0]),
        tpot_ms=LatencySummary.from_values([2.0]),
        itl_ms=LatencySummary.from_values([2.0]),
        interactivity_tok_s=LatencySummary.from_values([500.0]),
        turn_latency_ms=lat,
        output_tok_s=400.0,
        prompt_tok_s=8000.0,
        total_prompt_tokens=16000,
        total_completion_tokens=800,
        total_cached_tokens=11200,
        cached_tokens_reported_turns=10,
        theoretical_prefix_hit_rate=0.75,
        observed_cache_hit_rate=0.70,
        warm_cold_ttft_speedup=4.0,
        completed_sessions_per_min=60.0,
        max_request_bytes=64000,
        starport_body_limit_ratio=0.015,
    )
    gate = GateSuiteResult(
        passed=True,
        checks=[GateCheckResult("ok", True, "ok", 5.0)],
        elapsed_ms=5.0,
    )
    ax = AgentXSuiteResult("quick", [pt_base], 2, 400.0, 500.0)
    sc = score_receipt(gate=gate, agentx=ax, agents=[])
    assert sc.verdict == "GOOD"
    assert sc.score >= 85
    rejected = replace(ax, observe_audit={"parity_ok": True, "request_count_match": False, "rows": 9, "status_200_rows": 9})
    result = score_receipt(gate=gate, agentx=rejected, agents=[])
    assert result.verdict == "FAIL"
    assert {f.category for f in result.findings if f.severity == "fail"} == {"reliability"}

    r1 = EvalReceipt.create(
        TargetMetadata("starport", "m", "starport-gateway"), gate=gate, agentx=ax, scorecard=sc
    ).to_dict()
    r2 = EvalReceipt.create(
        TargetMetadata("xengine", "m", "xengine"), gate=gate, agentx=ax, scorecard=sc
    ).to_dict()
    diff = compare_receipts(r1, r2)
    md = render_comparison_markdown(diff)
    assert "starport" in md and "xengine" in md
    assert diff["agentx_deltas"][0]["warm_ttft_p50_delta_ms"] == 0.0


def test_observe_rejects_mismatched_usage_and_extra_rows() -> None:
    from starport_eval.gates import summarize_observe_rows

    row = {"id": 1, "schema": "starport.v1", "status": 200, "prompt": 11, "completion": 3}
    assert summarize_observe_rows([row], 1, 11, 3)["parity_ok"]
    assert not summarize_observe_rows([row], 1, 10, 3)["parity_ok"]
    assert not summarize_observe_rows([row], 1, 11, 4)["parity_ok"]
    assert not summarize_observe_rows([row, row], 1, 22, 6)["parity_ok"]
    assert not summarize_observe_rows([{**row, "status": 503}], 1, 11, 3)["parity_ok"]
    failed = {**row, "id": 2, "status": 499}
    audit = summarize_observe_rows([row, failed], 2, 11, 3, expected_status_200=1)
    assert audit["parity_ok"]
    assert (audit["non_200_prompt_tokens"], audit["non_200_completion_tokens"]) == (11, 3)
    assert not summarize_observe_rows([row, failed], 2, 22, 6, expected_status_200=1)["parity_ok"]
    assert not summarize_observe_rows([row], 1, 11, 3, expected_status_200=0)["parity_ok"]
    rejected = summarize_observe_rows([row], 2, 11, 3, expected_status_200=1)
    assert rejected["parity_ok"] and not rejected["request_count_match"] and rejected["unobserved"] == 1
    assert not summarize_observe_rows([row], 2, 11, 3)["parity_ok"]
    assert not summarize_observe_rows([row], 2, 11, 3, expected_status_200=2)["parity_ok"]
    assert not summarize_observe_rows([row, failed], 1, 11, 3, expected_status_200=1)["parity_ok"]


async def test_warm_recall_does_not_inject_a_missing_answer() -> None:
    import re
    from unittest.mock import AsyncMock

    from starport_eval.client import ChatTurnResult, StarportClient
    from starport_eval.gates import run_gate_suite

    client = AsyncMock(spec=StarportClient)
    client.list_models.return_value = (200, {"data": [{"id": "test", "owned_by": "starport"}]}, None)
    client.chat_completion.side_effect = [
        ChatTurnResult(
            status_code=200, ok=True, stream=True, model_requested="test", model_returned="test",
            content=answer, reasoning_content="", done_seen=True, ttft_ms=1.0,
            prompt_tokens=500, completion_tokens=2, cached_tokens=200,
        )
        for answer in ["42", "42", "", ""]
    ]
    result = await run_gate_suite(client, model="test", require_auth=False, check_tool_calls=False)
    cold, warm = [call.kwargs["messages"] for call in client.chat_completion.await_args_list[-2:]]
    needle = re.search(r"STARPORT-PASSKEY-[A-F0-9]+", cold[1]["content"])
    assert needle
    assert [m["role"] for m in warm] == ["system", "user"]
    assert warm[1]["content"].count(needle.group()) == 1
    assert not result.passed


def test_xengine_metrics_boundaries():
    import pytest

    from starport_eval.xengine import COUNTERS, GAUGES, delta, parse_metrics

    body = "\n".join(f"xengine:{name} 0" for name in COUNTERS + GAUGES)
    before = parse_metrics(body + '\nxengine:request_outcomes_total{model="private"} 12')
    assert delta(before, before) == {"idle": True}
    after = dict(before, step_duration_seconds_total=2, kv_cache_usage_perc=0.3)
    assert delta(before, after) == {**dict.fromkeys(COUNTERS, 0), "step_duration_seconds_total": 2,
                                   "kv_before": 0, "kv_after": 0.3}
    for invalid in ("", body + "\n" + body, body.replace("running 0", "running 1"),
                    body.replace("hits_total 0", "hits_total NaN")):
        with pytest.raises(ValueError):
            parse_metrics(invalid)
    with pytest.raises(ValueError):
        delta(after, before)
    with pytest.raises(ValueError):
        delta(before, dict(after, spec_decode_num_accepted_tokens_total=1))


def test_drained_snapshot_retries_only_busy(monkeypatch):
    import pytest

    from starport_eval import xengine

    replies = iter([xengine.BusyEngine(), {"idle": 1}, ValueError()])

    def sample(port):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(xengine, "snapshot", sample)
    assert xengine.drained_snapshot(1) == {"idle": 1}
    with pytest.raises(ValueError):
        xengine.drained_snapshot(1)


async def test_disable_thinking_handles_null_and_preserves_other_template_fields(monkeypatch):
    from unittest.mock import AsyncMock

    from starport_eval.client import StarportClient

    async with StarportClient("https://example.org", disable_thinking=True) as client:
        send = AsyncMock()
        monkeypatch.setattr(client, "_chat_stream", send)
        for kwargs in (None, {"other": 42, "enable_thinking": True}):
            await client.chat_completion(model="test", messages=[], extra_body={"chat_template_kwargs": kwargs})
            body = json.loads(send.call_args.args[1])
            assert body["chat_template_kwargs"] == {**(kwargs or {}), "enable_thinking": False}


def test_optional_engine_groups_require_stable_complete_counters():
    import pytest

    from starport_eval.xengine import APC, GAUGES, REQUIRED, SPEC, delta, parse_metrics

    def sample(keys):
        return parse_metrics("\n".join(f"xengine:{key} 0" for key in REQUIRED + GAUGES + keys))

    for group in ((), SPEC, APC, SPEC + APC):
        before = sample(group)
        diff = delta(before, dict(before, step_duration_seconds_total=1))
        assert set(diff) == set(REQUIRED + group) | {"kv_before", "kv_after"}
    for group in (SPEC, APC):
        with pytest.raises(ValueError, match="partial"):
            sample(group[:-1])
        with pytest.raises(ValueError, match="changed"):
            delta(sample(group), sample(()))


def test_observe_pages_and_cursor_gaps(monkeypatch):
    import pytest

    from starport_eval import gates

    pages = iter([[{"id": n} for n in range(1, 10001)], [{"id": 10001}], [{"id": 9}]])
    monkeypatch.setattr(gates, "_observe_page", lambda *_: next(pages))
    assert len(gates.query_starport_observe(Path(), Path())) == 10001
    with pytest.raises(ValueError, match="cursor"):
        gates.query_starport_observe(Path(), Path(), after=7)
