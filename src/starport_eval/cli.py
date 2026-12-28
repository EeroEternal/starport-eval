"""Command-line interface for starport-eval."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

from starport_eval.agents import ADAPTERS, AgentConfig, run_agent_suite
from starport_eval.agentx import BUILTIN_PROFILES, run_agentx_sweep
from starport_eval.client import StarportClient, resolve_api_key
from starport_eval.compare import (
    compare_receipts,
    render_comparison_markdown,
    render_receipt_markdown,
    score_receipt,
)
from starport_eval.gates import run_gate_suite
from starport_eval.local_stack import launch_local_starport_stack
from starport_eval.schema import AgentHarnessSummary, EvalReceipt, TargetMetadata
from starport_eval.tasks import BUILTIN_TASKS, select_tasks


def _add_endpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", required=True, help="Starport/Nebula/XEngine base URL (with or without /v1)")
    parser.add_argument("--model", required=True, help="Exact model ID served by the endpoint")
    parser.add_argument("--api-key", default=None, help="Bearer API key (or use --key-file)")
    parser.add_argument("--key-file", type=Path, default=None, help="Path to Bearer API key file (e.g. team-a.key)")
    parser.add_argument("--ca-file", type=Path, default=None, help="Custom TLS CA PEM path (e.g. ca.pem)")
    parser.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification (dev only)")
    parser.add_argument("--label", default="starport-target", help="Human-readable label for receipts/reports")
    parser.add_argument(
        "--stack-layer",
        default="starport-gateway",
        choices=["starport-gateway", "starport-node", "nebula", "xengine", "other"],
        help="Stack layer under test",
    )
    parser.add_argument("--hardware", default="unknown", help="Hardware tag (e.g. 8x5090-TP8)")
    parser.add_argument("--replicas", type=int, default=1, help="Number of replicas behind the endpoint")
    parser.add_argument("--starport-bin", type=Path, default=None, help="Optional path to starport binary for `observe` audit")
    parser.add_argument("--starport-gateway-dir", type=Path, default=None, help="Optional Starport gateway working dir with usage.db")
    parser.add_argument("--output", type=Path, default=None, help="Save JSON receipt (starport.eval.v1)")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Save Markdown report")


def _parse_int_list(raw: str) -> list[int]:
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"Invalid positive int list: {raw!r}")
    return vals


def _save_outputs(receipt: EvalReceipt, output: Path | None, md_out: Path | None) -> str:
    md = render_receipt_markdown(receipt)
    if output is not None:
        receipt.save(output)
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(md, encoding="utf-8")
    return md


async def _cmd_gate(args: argparse.Namespace) -> int:
    api_key = resolve_api_key(args.api_key, args.key_file)
    expected_owner = None if args.expected_owner == "any" else args.expected_owner
    async with StarportClient(
        base_url=args.base_url,
        api_key=api_key,
        ca_file=args.ca_file,
        insecure=args.insecure,
        disable_thinking=args.disable_thinking,
    ) as client:
        gate = await run_gate_suite(
            client,
            model=args.model,
            expected_owner=expected_owner,
            require_auth=not args.no_auth,
            needle_tokens=args.needle_tokens,
            needle_output_tokens=args.needle_output_tokens,
            needle_kind=args.needle_kind,
            check_tool_calls=not args.skip_tool_calls,
            starport_bin=args.starport_bin,
            starport_gateway_dir=args.starport_gateway_dir,
        )
    sc = score_receipt(gate=gate, agentx=None, agents=[])
    receipt = EvalReceipt.create(
        target=TargetMetadata(
            label=args.label + ("-no-thinking" if args.disable_thinking else ""),
            model=args.model,
            stack_layer=args.stack_layer,
            hardware=args.hardware,
            replicas=args.replicas,
        ),
        gate=gate,
        scorecard=sc,
    )
    print(_save_outputs(receipt, args.output, args.markdown_out))
    return 0 if gate.passed else 1


async def _cmd_agentx(args: argparse.Namespace) -> int:
    api_key = resolve_api_key(args.api_key, args.key_file)
    concs = _parse_int_list(args.concurrencies)
    async with StarportClient(
        base_url=args.base_url,
        api_key=api_key,
        ca_file=args.ca_file,
        insecure=args.insecure,
        disable_thinking=args.disable_thinking,
        max_connections=max(64, max(concs) * 8),
    ) as client:
        ax = await run_agentx_sweep(
            client,
            model=args.model,
            profile_name=args.profile,
            metrics_ports=tuple(args.xengine_metrics_port),
            concurrencies=concs,
            sessions_per_lane=args.sessions_per_lane,
            seed=args.seed,
            delay_scale=args.delay_scale,
            trace_file=args.trace_file,
            starport_bin=args.starport_bin,
            starport_gateway_dir=args.starport_gateway_dir,
        )
    sc = score_receipt(gate=None, agentx=ax, agents=[])
    receipt = EvalReceipt.create(
        target=TargetMetadata(
            label=args.label + ("-no-thinking" if args.disable_thinking else ""),
            model=args.model,
            stack_layer=args.stack_layer,
            hardware=args.hardware,
            replicas=args.replicas,
        ),
        agentx=ax,
        scorecard=sc,
    )
    print(_save_outputs(receipt, args.output, args.markdown_out))
    return 0 if sc.verdict != "FAIL" else 1


async def _cmd_agent(args: argparse.Namespace) -> int:
    api_key = resolve_api_key(args.api_key, args.key_file)
    harness_names = [h.strip() for h in args.harnesses.split(",") if h.strip()]
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
    tasks = select_tasks(task_ids)
    cfg = AgentConfig(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        ca_file=args.ca_file,
        insecure=args.insecure,
        context_window=args.context_window,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout_s,
    )
    summaries: list[AgentHarnessSummary] = []
    for name in harness_names:
        if name not in ADAPTERS:
            raise ValueError(f"Unknown agent harness {name!r}; choose from {sorted(ADAPTERS)}")
        adapter = ADAPTERS[name]()
        summaries.append(
            await run_agent_suite(
                adapter,
                tasks=tasks,
                config=cfg,
                concurrency=args.concurrency,
                repeats=args.repeats,
            )
        )
    sc = score_receipt(gate=None, agentx=None, agents=summaries)
    receipt = EvalReceipt.create(
        target=TargetMetadata(
            label=args.label,
            model=args.model,
            stack_layer=args.stack_layer,
            hardware=args.hardware,
            replicas=args.replicas,
        ),
        agents=summaries,
        scorecard=sc,
    )
    print(_save_outputs(receipt, args.output, args.markdown_out))
    return 0 if sc.verdict != "FAIL" else 1


async def _cmd_full(args: argparse.Namespace) -> int:
    api_key = resolve_api_key(args.api_key, args.key_file)
    expected_owner = None if args.expected_owner == "any" else args.expected_owner
    concs = _parse_int_list(args.concurrencies)

    async with StarportClient(
        base_url=args.base_url,
        api_key=api_key,
        ca_file=args.ca_file,
        insecure=args.insecure,
        disable_thinking=args.disable_thinking,
        max_connections=max(64, max(concs) * 8),
    ) as client:
        gate = await run_gate_suite(
            client,
            model=args.model,
            expected_owner=expected_owner,
            require_auth=not args.no_auth,
            needle_tokens=args.needle_tokens,
            needle_output_tokens=args.needle_output_tokens,
            needle_kind=args.needle_kind,
            starport_bin=args.starport_bin,
            starport_gateway_dir=args.starport_gateway_dir,
        )
        ax = None
        agents: list[AgentHarnessSummary] = []
        if gate.passed or args.continue_on_gate_fail:
            ax = await run_agentx_sweep(
                client,
                model=args.model,
                profile_name=args.profile,
                concurrencies=concs,
                sessions_per_lane=args.sessions_per_lane,
                seed=args.seed,
                delay_scale=args.delay_scale,
                trace_file=args.trace_file,
                starport_bin=args.starport_bin,
                starport_gateway_dir=args.starport_gateway_dir,
            )

    if (gate.passed or args.continue_on_gate_fail) and args.harnesses:
        harness_names = [h.strip() for h in args.harnesses.split(",") if h.strip()]
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
        tasks = select_tasks(task_ids)
        cfg = AgentConfig(
            base_url=args.base_url,
            model=args.model,
            api_key=api_key,
            ca_file=args.ca_file,
            insecure=args.insecure,
            context_window=args.context_window,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
        )
        for name in harness_names:
            adapter = ADAPTERS[name]()
            agents.append(
                await run_agent_suite(
                    adapter,
                    tasks=tasks,
                    config=cfg,
                    concurrency=args.agent_concurrency,
                    repeats=1,
                )
            )

    sc = score_receipt(gate=gate, agentx=ax, agents=agents)
    receipt = EvalReceipt.create(
        target=TargetMetadata(
            label=args.label + ("-no-thinking" if args.disable_thinking else ""),
            model=args.model,
            stack_layer=args.stack_layer,
            hardware=args.hardware,
            replicas=args.replicas,
        ),
        gate=gate,
        agentx=ax,
        agents=agents,
        scorecard=sc,
    )
    print(_save_outputs(receipt, args.output, args.markdown_out))
    return 0 if sc.verdict != "FAIL" else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    cand = EvalReceipt.load(args.candidate)
    base = EvalReceipt.load(args.baseline)
    diff = compare_receipts(cand, base)
    md = render_comparison_markdown(diff)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(diff, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")
    print(md)
    return 0


async def _cmd_local_demo(args: argparse.Namespace) -> int:
    starport_bin = args.starport_bin
    if not starport_bin.exists():
        alt = Path.home() / "dev/starport/target/release/starport"
        if alt.exists():
            starport_bin = alt
    with launch_local_starport_stack(
        starport_bin=starport_bin,
        model=args.model,
        replicas=args.replicas,
    ) as stack:
        concs = _parse_int_list(args.concurrencies)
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
            ax = await run_agentx_sweep(
                client,
                model=stack.model,
                profile_name="quick",
                concurrencies=concs,
                delay_scale=0.1,
                starport_bin=stack.starport_bin,
                starport_gateway_dir=stack.gateway_dir,
            )
        agents: list[AgentHarnessSummary] = []
        harness_names = [h.strip() for h in args.harnesses.split(",") if h.strip()]
        tasks = select_tasks(["bugfix_token_bucket"])
        cfg = AgentConfig(
            base_url=stack.gateway_url,
            model=stack.model,
            api_key=stack.api_key,
            ca_file=stack.ca_file,
            timeout_s=90,
        )
        for name in harness_names:
            agents.append(
                await run_agent_suite(ADAPTERS[name](), tasks=tasks, config=cfg, concurrency=1)
            )

        sc = score_receipt(gate=gate, agentx=ax, agents=agents)
        receipt = EvalReceipt.create(
            target=TargetMetadata(
                label=f"local-starport-r{args.replicas}",
                model=stack.model,
                stack_layer="starport-gateway",
                hardware="local-mock-xengine",
                replicas=args.replicas,
            ),
            gate=gate,
            agentx=ax,
            agents=agents,
            scorecard=sc,
        )
        print(_save_outputs(receipt, args.output, args.markdown_out))
        return 0 if sc.verdict != "FAIL" else 1


def _cmd_list() -> int:
    print("AgentX Profiles:")
    for name, prof in BUILTIN_PROFILES.items():
        print(f"  - {name:16s} {prof.description}")
    print("\nCoding Agent Tasks:")
    for tid, task in BUILTIN_TASKS.items():
        print(f"  - {tid:26s} {task.title}")
    print("\nAgent Harnesses:")
    for name in sorted(ADAPTERS):
        if name == "builtin":
            loc = "built-in (always available)"
        else:
            loc = shutil.which(name) or "NOT FOUND on PATH"
        print(f"  - {name:10s} {loc}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="starport-eval",
        description="Inference (AgentX-style) and coding-agent (dsh/pi/builtin) evaluation benchmark for Starport + Nebula + XEngine.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="List built-in AgentX profiles, coding tasks, and detected agent binaries")

    g = sub.add_parser("gate", help="Run fail-stop contract, SSE, tool-call, needle+APC, and observe gates")
    _add_endpoint_args(g)
    g.add_argument("--expected-owner", default="starport", help="Expected owned_by in /v1/models ('any' to skip)")
    g.add_argument("--no-auth", action="store_true", help="Skip 401 unauthenticated check (e.g. direct XEngine)")
    g.add_argument("--needle-tokens", type=int, default=3072, help="Approx token length for needle+prefix check")
    g.add_argument("--needle-output-tokens", type=int, default=64)
    g.add_argument("--needle-kind", choices=["passkey", "label"], default="passkey")
    g.add_argument("--disable-thinking", action="store_true", help="Explicitly request non-thinking inference")
    g.add_argument("--skip-tool-calls", action="store_true", help="Skip tool-call streaming gate")

    ax = sub.add_parser("agentx", help="Run AgentX-inspired multi-turn prefix-sharing & subagent-branching sweep")
    _add_endpoint_args(ax)
    ax.add_argument("--xengine-metrics-port", type=int, action="append", default=[], help="Isolated loopback XEngine port, once per replica")
    ax.add_argument("--profile", default="coding-session", choices=sorted(BUILTIN_PROFILES))
    ax.add_argument("--disable-thinking", action="store_true", help="Explicitly request non-thinking inference")
    ax.add_argument("--trace-file", type=Path, default=None, help="Optional JSONL trace file to replay instead of built-in profile")
    ax.add_argument("--concurrencies", default="1,2,4", help="Comma-separated concurrent session lanes (e.g. 1,2,4,8)")
    ax.add_argument("--sessions-per-lane", type=int, default=1, help="Sequential sessions executed per concurrency lane")
    ax.add_argument("--seed", type=int, default=42)
    ax.add_argument("--delay-scale", type=float, default=1.0, help="Scale inter-turn tool/think pauses (0 to disable)")

    ag = sub.add_parser("agent", help="Run real coding agents (dsh, pi, builtin) in isolated sandboxes with deterministic verifiers")
    _add_endpoint_args(ag)
    ag.add_argument("--harnesses", default="builtin,pi,dsh", help="Comma-separated harnesses: builtin,pi,dsh")
    ag.add_argument("--tasks", default="all", help="Comma-separated task IDs or 'all'")
    ag.add_argument("--concurrency", type=int, default=1, help="Concurrent agent sessions running against Starport")
    ag.add_argument("--repeats", type=int, default=1, help="Number of repeats per task")
    ag.add_argument("--context-window", type=int, default=128000)
    ag.add_argument("--max-tokens", type=int, default=4096)
    ag.add_argument("--timeout-s", type=int, default=180)

    fl = sub.add_parser("full", help="Run full evaluation: Gates + AgentX Sweep + Coding Agents + Scorecard")
    _add_endpoint_args(fl)
    fl.add_argument("--expected-owner", default="starport")
    fl.add_argument("--no-auth", action="store_true")
    fl.add_argument("--needle-tokens", type=int, default=3072)
    fl.add_argument("--needle-output-tokens", type=int, default=64)
    fl.add_argument("--needle-kind", choices=["passkey", "label"], default="passkey")
    fl.add_argument("--disable-thinking", action="store_true", help="Disable thinking for gate and AgentX requests only")
    fl.add_argument("--continue-on-gate-fail", action="store_true")
    fl.add_argument("--profile", default="coding-session", choices=sorted(BUILTIN_PROFILES))
    fl.add_argument("--trace-file", type=Path, default=None)
    fl.add_argument("--concurrencies", default="1,2,4")
    fl.add_argument("--sessions-per-lane", type=int, default=1)
    fl.add_argument("--seed", type=int, default=42)
    fl.add_argument("--delay-scale", type=float, default=1.0)
    fl.add_argument("--harnesses", default="builtin,pi,dsh", help="Empty string to skip coding agents")
    fl.add_argument("--tasks", default="all")
    fl.add_argument("--agent-concurrency", type=int, default=1)
    fl.add_argument("--context-window", type=int, default=128000)
    fl.add_argument("--max-tokens", type=int, default=4096)
    fl.add_argument("--timeout-s", type=int, default=180)

    cmp_p = sub.add_parser("compare", help="Compare Candidate vs Baseline receipts (e.g. Starport vs direct XEngine)")
    cmp_p.add_argument("candidate", type=Path, help="Candidate receipt JSON")
    cmp_p.add_argument("--baseline", type=Path, required=True, help="Baseline receipt JSON")
    cmp_p.add_argument("--json-out", type=Path, default=None)
    cmp_p.add_argument("--markdown-out", type=Path, default=None)

    demo = sub.add_parser("local-demo", help="Boot local Mock XEngine + Mock Nebula + REAL Starport binary and run full eval")
    demo.add_argument(
        "--starport-bin",
        type=Path,
        default=Path.home() / "dev/starport/target/debug/starport",
        help="Path to compiled starport binary",
    )
    demo.add_argument("--model", default="qwen3-coder-demo")
    demo.add_argument("--replicas", type=int, default=1, help="Number of mock Nebula+XEngine replicas behind Starport Node")
    demo.add_argument("--concurrencies", default="1,2,4")
    demo.add_argument("--harnesses", default="builtin", help="Comma-separated harnesses to run locally (builtin,pi,dsh)")
    demo.add_argument("--output", type=Path, default=None)
    demo.add_argument("--markdown-out", type=Path, default=None)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "list":
        return _cmd_list()
    if args.cmd == "compare":
        return _cmd_compare(args)
    if args.cmd == "gate":
        return asyncio.run(_cmd_gate(args))
    if args.cmd == "agentx":
        return asyncio.run(_cmd_agentx(args))
    if args.cmd == "agent":
        return asyncio.run(_cmd_agent(args))
    if args.cmd == "full":
        return asyncio.run(_cmd_full(args))
    if args.cmd == "local-demo":
        return asyncio.run(_cmd_local_demo(args))
    return 2


if __name__ == "__main__":
    sys.exit(main())
