"""End-to-end integration tests against the REAL compiled Starport Rust binary + TLS."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from starport_eval.agents import (
    AgentConfig,
    BuiltinReActAdapter,
    DshAgentAdapter,
    PiAgentAdapter,
    run_agent_suite,
)
from starport_eval.agentx import run_agentx_sweep
from starport_eval.client import StarportClient
from starport_eval.compare import compare_receipts, render_receipt_markdown, score_receipt
from starport_eval.gates import run_gate_suite
from starport_eval.local_stack import launch_local_starport_stack
from starport_eval.schema import EvalReceipt, TargetMetadata
from starport_eval.tasks import select_tasks

STARPORT_BIN = Path.home() / "dev/starport/target/debug/starport"


@pytest.mark.skipif(not STARPORT_BIN.exists(), reason="compiled starport binary not found")
async def test_real_starport_full_e2e() -> None:
    with launch_local_starport_stack(
        starport_bin=STARPORT_BIN,
        model="qwen3-e2e-test",
        replicas=1,
    ) as stack:
        # 1. Fail-stop gates + `starport observe` reconciliation
        async with StarportClient(
            base_url=stack.gateway_url,
            api_key=stack.api_key,
            ca_file=stack.ca_file,
        ) as client:
            gate = await run_gate_suite(
                client,
                model=stack.model,
                expected_owner="starport",
                require_auth=True,
                needle_tokens=1024,
                starport_bin=stack.starport_bin,
                starport_gateway_dir=stack.gateway_dir,
            )
            assert gate.passed, f"Gate failed: {gate.checks}"
            assert gate.observe_audit is not None
            assert gate.observe_audit["parity_ok"] is True

            # 2. AgentX multi-turn prefix-sharing & subagent-branching sweep
            ax_gw = await run_agentx_sweep(
                client,
                model=stack.model,
                profile_name="quick",
                concurrencies=[1, 2],
                delay_scale=0.05,
                starport_bin=stack.starport_bin,
                starport_gateway_dir=stack.gateway_dir,
            )
            assert len(ax_gw.points) == 2
            for pt in ax_gw.points:
                assert pt.replica_requests and sum(pt.replica_requests.values()) == pt.total_turns
                assert pt.error_rate == 0.0
                assert pt.incomplete_streams == 0
                assert pt.observed_cache_hit_rate is not None
                assert pt.observed_cache_hit_rate > 0.50
                assert pt.warm_cold_ttft_speedup is not None and pt.warm_cold_ttft_speedup > 1.0

        # 3. Direct XEngine baseline for overhead comparison
        async with StarportClient(base_url=stack.xengine_url) as xe_client:
            ax_xe = await run_agentx_sweep(
                xe_client,
                model=stack.model,
                profile_name="quick",
                concurrencies=[1, 2],
                delay_scale=0.05,
            )

        # 4. Builtin coding agent solves task end-to-end through Starport HTTPS
        cfg = AgentConfig(
            base_url=stack.gateway_url,
            model=stack.model,
            api_key=stack.api_key,
            ca_file=stack.ca_file,
            timeout_s=60,
        )
        builtin_sum = await run_agent_suite(
            BuiltinReActAdapter(),
            tasks=select_tasks(["bugfix_token_bucket"]),
            config=cfg,
            concurrency=1,
        )
        assert builtin_sum.pass_rate == 1.0
        assert builtin_sum.total_http_errors == 0

        sc = score_receipt(gate=gate, agentx=ax_gw, agents=[builtin_sum])
        assert sc.verdict == "GOOD"

        gw_receipt = EvalReceipt.create(
            TargetMetadata("starport-gw", stack.model, "starport-gateway"),
            gate=gate,
            agentx=ax_gw,
            agents=[builtin_sum],
            scorecard=sc,
        )
        xe_receipt = EvalReceipt.create(
            TargetMetadata("xengine-direct", stack.model, "xengine"),
            agentx=ax_xe,
        )
        diff = compare_receipts(gw_receipt.to_dict(), xe_receipt.to_dict())
        assert len(diff["agentx_deltas"]) == 2
        md = render_receipt_markdown(gw_receipt)
        assert "Verdict: **GOOD**" in md


@pytest.mark.skipif(
    not STARPORT_BIN.exists() or not shutil.which("pi"),
    reason="starport binary or pi CLI not installed",
)
async def test_real_pi_agent_through_starport() -> None:
    with launch_local_starport_stack(starport_bin=STARPORT_BIN, model="qwen3-pi-test") as stack:
        cfg = AgentConfig(
            base_url=stack.gateway_url,
            model=stack.model,
            api_key=stack.api_key,
            ca_file=stack.ca_file,
            timeout_s=60,
        )
        summary = await run_agent_suite(
            PiAgentAdapter(),
            tasks=select_tasks(["bugfix_token_bucket"]),
            config=cfg,
            concurrency=1,
        )
        assert summary.pass_rate == 1.0, f"pi failed: {summary.outcomes}"
        assert summary.total_http_errors == 0
        assert summary.total_tool_calls >= 1


@pytest.mark.skipif(
    not STARPORT_BIN.exists() or not shutil.which("dsh"),
    reason="starport binary or dsh CLI not installed",
)
async def test_real_dsh_agent_through_starport() -> None:
    with launch_local_starport_stack(starport_bin=STARPORT_BIN, model="qwen3-dsh-test") as stack:
        cfg = AgentConfig(
            base_url=stack.gateway_url,
            model=stack.model,
            api_key=stack.api_key,
            ca_file=stack.ca_file,
            timeout_s=90,
        )
        summary = await run_agent_suite(
            DshAgentAdapter(),
            tasks=select_tasks(["bugfix_token_bucket"]),
            config=cfg,
            concurrency=1,
        )
        assert summary.pass_rate == 1.0, f"dsh failed: {summary.outcomes}"
        assert summary.total_http_errors == 0


@pytest.mark.skipif(not STARPORT_BIN.exists(), reason="compiled starport binary not found")
def test_full_label_flags(tmp_path):
    import json

    from starport_eval.cli import main

    output = tmp_path / "full.json"
    with launch_local_starport_stack(starport_bin=STARPORT_BIN, model="test", replicas=1) as stack:
        result = main(["full", "--base-url", stack.gateway_url, "--model", stack.model,
                       "--api-key", stack.api_key, "--ca-file", str(stack.ca_file),
                       "--disable-thinking", "--needle-kind", "label", "--needle-output-tokens", "256",
                       "--profile", "quick", "--concurrencies", "1", "--delay-scale", "0",
                       "--harnesses", "", "--output", str(output)])
    assert result == 0
    receipt = json.loads(output.read_text())
    assert receipt["target"]["label"].endswith("-no-thinking")
    assert receipt["gate"]["passed"]
    assert any(c["metrics"].get("needle_kind") == "label" for c in receipt["gate"]["checks"])
