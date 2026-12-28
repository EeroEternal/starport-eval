"""Scorecard evaluation, candidate-vs-baseline comparison, and Markdown report rendering."""

from __future__ import annotations

from typing import Any

from starport_eval.schema import (
    AgentHarnessSummary,
    AgentXSuiteResult,
    EvalReceipt,
    GateSuiteResult,
    Scorecard,
    VerdictFinding,
)


def score_receipt(
    *,
    gate: GateSuiteResult | None,
    agentx: AgentXSuiteResult | None,
    agents: list[AgentHarnessSummary],
) -> Scorecard:
    findings: list[VerdictFinding] = []
    score = 100
    hard_fail = False

    # 1. Fail-stop contract gates
    if gate is not None:
        if not gate.passed:
            hard_fail = True
            failed_names = [c.name for c in gate.checks if not c.passed]
            findings.append(
                VerdictFinding(
                    severity="fail",
                    category="gates",
                    message=f"Fail-stop gates failed: {', '.join(failed_names)}.",
                )
            )
            score -= 50
        else:
            findings.append(
                VerdictFinding(
                    severity="pass",
                    category="gates",
                    message=f"All {len(gate.checks)} contract/tool-call/needle gates passed.",
                )
            )
        if gate.observe_audit is not None and not gate.observe_audit.get("parity_ok"):
            score -= 10
            findings.append(
                VerdictFinding(
                    severity="warn",
                    category="metering",
                    message="Starport `observe` metering audit showed missing usage or row mismatch.",
                )
            )

    # 2. AgentX serving quality & KV-cache efficiency
    if agentx is not None and agentx.points:
        if agentx.observe_audit is not None and not agentx.observe_audit.get("parity_ok"):
            hard_fail = True
            findings.append(VerdictFinding(severity="fail", category="metering", message="AgentX usage audit failed."))
        if agentx.observe_audit and (
            agentx.observe_audit.get("status_200_rows") != agentx.observe_audit.get("rows")
            or agentx.observe_audit.get("request_count_match") is False
        ):
            hard_fail = True
            findings.append(VerdictFinding(severity="fail", category="reliability", message="AgentX recorded non-200 responses or unmatched requests."))
        max_err = max(p.error_rate for p in agentx.points)
        total_incomplete = sum(p.incomplete_streams for p in agentx.points)
        total_413 = sum(p.payload_limit_rejects for p in agentx.points)
        max_body_ratio = max(p.starport_body_limit_ratio for p in agentx.points)

        if max_err > 0.05 or total_incomplete > 0:
            hard_fail = hard_fail or (max_err > 0.15)
            score -= 25 if max_err > 0.15 else 12
            findings.append(
                VerdictFinding(
                    severity="fail" if max_err > 0.15 else "warn",
                    category="reliability",
                    message=(
                        f"AgentX peak error rate {max_err * 100:.1f}% "
                        f"(incomplete_streams={total_incomplete})."
                    ),
                )
            )
        else:
            findings.append(
                VerdictFinding(
                    severity="pass",
                    category="reliability",
                    message=f"AgentX stream stability clean across concurrencies {[p.concurrency for p in agentx.points]} (peak err {max_err * 100:.1f}%).",
                )
            )

        if total_413 > 0:
            score -= 15
            findings.append(
                VerdictFinding(
                    severity="warn",
                    category="router-limit",
                    message=f"Hit Starport 4 MiB DefaultBodyLimit ({total_413} HTTP 413 responses); long-context agents need a higher body cap.",
                )
            )
        elif max_body_ratio > 0.70:
            findings.append(
                VerdictFinding(
                    severity="warn",
                    category="router-limit",
                    message=f"Peak request reached {max_body_ratio * 100:.0f}% of Starport's 4 MiB body limit.",
                )
            )

        # Prefix cache capture audit (comparing observed vs theoretical)
        cache_ratios = [
            (p.concurrency, p.observed_cache_hit_rate, p.theoretical_prefix_hit_rate, p.warm_cold_ttft_speedup)
            for p in agentx.points
        ]
        reported = [r for r in cache_ratios if r[1] is not None and r[2] > 0.25]
        if reported:
            capture = [obs / theo for _, obs, theo, _ in reported if obs is not None]
            avg_capture = sum(capture) / len(capture)
            if avg_capture < 0.60:
                score -= 15
                findings.append(
                    VerdictFinding(
                        severity="warn",
                        category="kv-cache",
                        message=(
                            f"Low prefix-cache capture ({avg_capture * 100:.0f}% of theoretical ceiling). "
                            "Check XEngine APC settings or multi-replica KV thrashing under Starport's stateless load balancer."
                        ),
                    )
                )
            else:
                findings.append(
                    VerdictFinding(
                        severity="pass",
                        category="kv-cache",
                        message=f"Strong prefix-cache capture ({avg_capture * 100:.0f}% of AgentX theoretical ceiling).",
                    )
                )
        else:
            speedups = [r[3] for r in cache_ratios if r[3] is not None]
            if speedups and max(speedups) < 1.25:
                score -= 8
                findings.append(
                    VerdictFinding(
                        severity="warn",
                        category="kv-cache",
                        message=f"No cached_tokens telemetry reported and warm/cold TTFT speedup was only {max(speedups):.2f}x.",
                    )
                )

    # 3. End-to-end coding agent harnesses (dsh, pi, builtin)
    for summary in agents:
        if summary.tasks_total == 0:
            continue
        if summary.total_http_errors > 0:
            score -= 12
            findings.append(
                VerdictFinding(
                    severity="warn",
                    category=f"agent:{summary.harness}",
                    message=f"{summary.harness} saw {summary.total_http_errors} HTTP/SSE errors talking to Starport.",
                )
            )
        if summary.pass_rate < 0.50:
            score -= 20
            findings.append(
                VerdictFinding(
                    severity="fail" if summary.pass_rate == 0.0 else "warn",
                    category=f"agent:{summary.harness}",
                    message=f"{summary.harness} passed {summary.tasks_passed}/{summary.tasks_total} tasks ({summary.pass_rate * 100:.0f}%).",
                )
            )
            if summary.pass_rate == 0.0:
                hard_fail = True
        else:
            findings.append(
                VerdictFinding(
                    severity="pass",
                    category=f"agent:{summary.harness}",
                    message=(
                        f"{summary.harness} passed {summary.tasks_passed}/{summary.tasks_total} tasks "
                        f"(mean {summary.mean_task_wall_s:.1f}s, {summary.mean_turns:.1f} turns, "
                        f"tool_err={summary.tool_error_rate * 100:.1f}%)."
                    ),
                )
            )

    score = max(0, min(100, score))
    if hard_fail or score < 55:
        verdict = "FAIL"
    elif score >= 85 and not any(f.severity == "fail" for f in findings):
        verdict = "GOOD"
    else:
        verdict = "ACCEPTABLE_WITH_CAVEATS"

    return Scorecard(verdict=verdict, score=score, findings=findings)


def _fmt(val: float | None, suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}{suffix}"


def render_receipt_markdown(receipt: EvalReceipt | dict[str, Any]) -> str:
    data = receipt.to_dict() if isinstance(receipt, EvalReceipt) else receipt
    target = data["target"]
    lines: list[str] = [
        f"# Starport Evaluation Report — `{target['label']}`",
        "",
        f"- **Model**: `{target['model']}`",
        f"- **Stack Layer**: `{target['stack_layer']}` (replicas={target.get('replicas', 1)})",
        f"- **Hardware**: `{target.get('hardware', 'unknown')}`",
        f"- **Timestamp**: `{data['created_at']}`",
        "",
    ]

    sc = data.get("scorecard")
    if sc:
        lines.extend(
            [
                f"## Verdict: **{sc['verdict']}** (Score: **{sc['score']}/100**)",
                "",
            ]
        )
        for f in sc.get("findings") or []:
            icon = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}.get(f["severity"], "INFO")
            lines.append(f"- **[{icon}]** `{f['category']}`: {f['message']}")
        lines.append("")

    gate = data.get("gate")
    if gate:
        lines.extend(
            [
                f"## 1. Fail-Stop Contract & Router Gates ({'PASS' if gate['passed'] else 'FAIL'})",
                "",
                "| Check | Status | Elapsed | Detail |",
                "|---|---|---:|---|",
            ]
        )
        for chk in gate["checks"]:
            status = "PASS" if chk["passed"] else "FAIL"
            lines.append(
                f"| `{chk['name']}` | **{status}** | {chk['elapsed_ms']:.1f} ms | {chk['detail']} |"
            )
        lines.append("")

    agentx = data.get("agentx")
    if agentx and agentx.get("points"):
        lines.extend(
            [
                f"## 2. AgentX Agentic Inference Benchmark (`{agentx['profile']}`)",
                "",
                f"- **Detected Knee Concurrency**: `{agentx.get('knee_concurrency')}`",
                f"- **Peak Output Throughput**: `{agentx.get('best_output_tok_s', 0.0):.2f} tok/s`",
                f"- **Peak User Interactivity (p50)**: `{_fmt(agentx.get('best_p50_interactivity_tok_s'), ' tok/s')}`",
                "",
                "| Concurrency | Sessions | Err % | Cold TTFT p50 | Warm TTFT p50 | Subagent TTFT p50 | Warm/Cold | Interactivity p50 | Output tok/s | Cache Hit (Obs / Theo) | Max Body % |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for p in agentx["points"]:
            obs_c = (
                f"{p['observed_cache_hit_rate'] * 100:.1f}%"
                if p.get("observed_cache_hit_rate") is not None
                else "n/a"
            )
            theo_c = f"{p['theoretical_prefix_hit_rate'] * 100:.1f}%"
            lines.append(
                f"| {p['concurrency']} | {p['sessions_completed']}/{p['sessions_started']} "
                f"| {p['error_rate'] * 100:.1f}% "
                f"| {_fmt(p['ttft_cold_ms']['p50'], ' ms')} "
                f"| {_fmt(p['ttft_warm_ms']['p50'], ' ms')} "
                f"| {_fmt(p['ttft_subagent_ms']['p50'], ' ms')} "
                f"| {_fmt(p.get('warm_cold_ttft_speedup'), 'x', 2)} "
                f"| {_fmt(p['interactivity_tok_s']['p50'], ' tok/s')} "
                f"| {p['output_tok_s']:.1f} "
                f"| {obs_c} / {theo_c} "
                f"| {p['starport_body_limit_ratio'] * 100:.1f}% |"
            )
        lines.append("")

    agents = data.get("agents") or []
    if agents:
        lines.extend(
            [
                "## 3. Coding Agent End-to-End Evaluation (`dsh` / `pi` / `builtin`)",
                "",
                "| Harness | Conc | Pass Rate | Mean Wall | Mean Turns | Tool Calls (Err %) | HTTP Errs | TTFT p50 | Interactivity p50 | Cache Hit |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a in agents:
            ch = f"{a['cache_hit_rate'] * 100:.1f}%" if a.get("cache_hit_rate") is not None else "n/a"
            lines.append(
                f"| `{a['harness']}` | {a['concurrency']} "
                f"| {a['tasks_passed']}/{a['tasks_total']} ({a['pass_rate'] * 100:.0f}%) "
                f"| {a['mean_task_wall_s']:.2f} s "
                f"| {a['mean_turns']:.1f} "
                f"| {a['total_tool_calls']} ({a['tool_error_rate'] * 100:.1f}%) "
                f"| {a['total_http_errors']} "
                f"| {_fmt(a['ttft_ms']['p50'], ' ms')} "
                f"| {_fmt(a['interactivity_tok_s']['p50'], ' tok/s')} "
                f"| {ch} |"
            )
        lines.append("")
        lines.append("### Per-Task Outcomes")
        lines.append("")
        lines.append("| Harness | Task | Pass | Wall | Turns | Tools | Verifier / Error |")
        lines.append("|---|---|---|---:|---:|---:|---|")
        for a in agents:
            for o in a.get("outcomes") or []:
                status = "PASS" if o["passed"] else "FAIL"
                note = o["verifier_summary"]
                if o.get("error"):
                    note = f"{note}; err: {o['error'][:120]}"
                note = note.replace("|", "/")
                lines.append(
                    f"| `{o['harness']}` | `{o['task_id']}` | **{status}** "
                    f"| {o['wall_time_s']:.2f} s | {o['turns']} | {o['tool_calls']} | {note} |"
                )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def compare_receipts(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> dict[str, Any]:
    """Compare Candidate (e.g. Starport+Nebula+XEngine) vs Baseline (e.g. direct XEngine)."""
    cand_label = candidate["target"]["label"]
    base_label = baseline["target"]["label"]

    agentx_deltas: list[dict[str, Any]] = []
    c_pts = {p["concurrency"]: p for p in (candidate.get("agentx") or {}).get("points", [])}
    b_pts = {p["concurrency"]: p for p in (baseline.get("agentx") or {}).get("points", [])}
    for conc in sorted(set(c_pts) & set(b_pts)):
        cp = c_pts[conc]
        bp = b_pts[conc]
        c_ttft = cp["ttft_warm_ms"]["p50"]
        b_ttft = bp["ttft_warm_ms"]["p50"]
        c_inter = cp["interactivity_tok_s"]["p50"]
        b_inter = bp["interactivity_tok_s"]["p50"]
        agentx_deltas.append(
            {
                "concurrency": conc,
                "warm_ttft_p50_delta_ms": _sub(c_ttft, b_ttft),
                "warm_ttft_p50_pct": _pct_delta(c_ttft, b_ttft),
                "interactivity_p50_pct": _pct_delta(c_inter, b_inter),
                "output_tok_s_pct": _pct_delta(cp["output_tok_s"], bp["output_tok_s"]),
                "error_rate_delta": round(cp["error_rate"] - bp["error_rate"], 4),
                "cache_hit_delta": _sub(
                    cp.get("observed_cache_hit_rate"), bp.get("observed_cache_hit_rate")
                ),
            }
        )

    agent_deltas: list[dict[str, Any]] = []
    c_agents = {a["harness"]: a for a in candidate.get("agents") or []}
    b_agents = {a["harness"]: a for a in baseline.get("agents") or []}
    for harness in sorted(set(c_agents) & set(b_agents)):
        ca = c_agents[harness]
        ba = b_agents[harness]
        agent_deltas.append(
            {
                "harness": harness,
                "pass_rate_delta": round(ca["pass_rate"] - ba["pass_rate"], 4),
                "wall_time_pct": _pct_delta(ca["mean_task_wall_s"], ba["mean_task_wall_s"]),
                "http_errors_delta": ca["total_http_errors"] - ba["total_http_errors"],
            }
        )

    return {
        "candidate": cand_label,
        "baseline": base_label,
        "candidate_verdict": (candidate.get("scorecard") or {}).get("verdict"),
        "baseline_verdict": (baseline.get("scorecard") or {}).get("verdict"),
        "agentx_deltas": agentx_deltas,
        "agent_deltas": agent_deltas,
    }


def render_comparison_markdown(diff: dict[str, Any]) -> str:
    lines: list[str] = [
        f"# Comparison: `{diff['candidate']}` vs `{diff['baseline']}`",
        "",
        f"- Candidate Verdict: **{diff.get('candidate_verdict') or 'n/a'}**",
        f"- Baseline Verdict: **{diff.get('baseline_verdict') or 'n/a'}**",
        "",
    ]
    if diff["agentx_deltas"]:
        lines.extend(
            [
                "## AgentX Serving Overhead / Delta",
                "",
                "| Concurrency | Δ Warm TTFT p50 | Δ Interactivity p50 | Δ Output tok/s | Δ Error Rate | Δ Cache Hit |",
                "|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in diff["agentx_deltas"]:
            lines.append(
                f"| {row['concurrency']} "
                f"| {_signed(row['warm_ttft_p50_delta_ms'], ' ms')} ({_signed(row['warm_ttft_p50_pct'], '%')}) "
                f"| {_signed(row['interactivity_p50_pct'], '%')} "
                f"| {_signed(row['output_tok_s_pct'], '%')} "
                f"| {_signed(row['error_rate_delta'] * 100.0, '%')} "
                f"| {_signed(row['cache_hit_delta'] * 100.0 if row['cache_hit_delta'] is not None else None, '%')} |"
            )
        lines.append("")
    if diff["agent_deltas"]:
        lines.extend(
            [
                "## Coding Agent End-to-End Delta",
                "",
                "| Harness | Δ Pass Rate | Δ Mean Wall Time | Δ HTTP Errors |",
                "|---|---:|---:|---:|",
            ]
        )
        for row in diff["agent_deltas"]:
            lines.append(
                f"| `{row['harness']}` "
                f"| {_signed(row['pass_rate_delta'] * 100.0, '%')} "
                f"| {_signed(row['wall_time_pct'], '%')} "
                f"| {row['http_errors_delta']:+d} |"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _sub(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return round(a - b, 3)


def _pct_delta(a: float | None, b: float | None) -> float | None:
    if a is None or b is None or b == 0:
        return None
    return round(((a - b) / b) * 100.0, 2)


def _signed(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val:+.2f}{suffix}"
