"""AgentX-inspired multi-turn, prefix-sharing, subagent-branching inference benchmark.

Draws directly from SemiAnalysis InferenceX / agentx-harness design principles:
- Per-session cache-busting markers ([rid:<hash>]) to prevent artificial cross-user KV sharing
- Byte-identical growing prefixes across sequential turns and concurrent subagent forks
- Realistic inter-turn tool/think pauses: max(0, trace_delay - api_elapsed)
- Theoretical prefix cache hit ceiling vs observed cache hit rate & warm/cold TTFT speedup
- Concurrency sweep to chart Interactivity (tok/s) vs Aggregate Output Throughput (tok/s)
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from starport_eval import xengine
from starport_eval.client import STARPORT_BODY_LIMIT_BYTES, ChatTurnResult, StarportClient
from starport_eval.gates import query_starport_observe, summarize_observe_rows
from starport_eval.schema import AgentXPointResult, AgentXSuiteResult, LatencySummary


@dataclass(frozen=True)
class TraceTurnSpec:
    turn_idx: int
    delta_input_tokens: int
    target_output_tokens: int
    delay_before_s: float = 0.0
    subagent_branches: int = 0
    subagent_delta_tokens: int = 384
    subagent_output_tokens: int = 96


@dataclass(frozen=True)
class AgentXProfile:
    name: str
    description: str
    base_context_tokens: int
    turns: int
    delta_tokens_per_turn: int
    output_tokens_per_turn: int
    subagent_turn_indices: tuple[int, ...] = ()
    subagent_fanout: int = 2
    subagent_delta_tokens: int = 512
    subagent_output_tokens: int = 96
    inter_turn_delay_s: float = 0.25
    sessions_per_lane: int = 1


BUILTIN_PROFILES: dict[str, AgentXProfile] = {
    "quick": AgentXProfile(
        name="quick",
        description="Fast smoke agentic trace: 4 turns, 1K->2.5K context, 1 subagent fork.",
        base_context_tokens=1024,
        turns=4,
        delta_tokens_per_turn=384,
        output_tokens_per_turn=64,
        subagent_turn_indices=(2,),
        subagent_fanout=2,
        subagent_delta_tokens=256,
        subagent_output_tokens=48,
        inter_turn_delay_s=0.05,
        sessions_per_lane=1,
    ),
    "coding-session": AgentXProfile(
        name="coding-session",
        description="Realistic coding agent trace: 10 turns, 4K->16K context, 2 subagent forks, tool pauses.",
        base_context_tokens=4096,
        turns=10,
        delta_tokens_per_turn=1280,
        output_tokens_per_turn=160,
        subagent_turn_indices=(3, 7),
        subagent_fanout=2,
        subagent_delta_tokens=512,
        subagent_output_tokens=128,
        inter_turn_delay_s=0.35,
        sessions_per_lane=1,
    ),
    "long-context": AgentXProfile(
        name="long-context",
        description="Long-context coding trace: 8 turns, 16K->48K context, stresses KV cache & TTFT scaling.",
        base_context_tokens=16384,
        turns=8,
        delta_tokens_per_turn=4096,
        output_tokens_per_turn=192,
        subagent_turn_indices=(4,),
        subagent_fanout=2,
        subagent_delta_tokens=1024,
        subagent_output_tokens=128,
        inter_turn_delay_s=0.4,
        sessions_per_lane=1,
    ),
    "burst-fanout": AgentXProfile(
        name="burst-fanout",
        description="Heavy subagent branching: 6 turns with 4-way concurrent forks stressing Starport slots & KV affinity.",
        base_context_tokens=4096,
        turns=6,
        delta_tokens_per_turn=1024,
        output_tokens_per_turn=128,
        subagent_turn_indices=(1, 3, 5),
        subagent_fanout=4,
        subagent_delta_tokens=512,
        subagent_output_tokens=96,
        inter_turn_delay_s=0.15,
        sessions_per_lane=1,
    ),
}


def load_trace_specs(path: Path) -> list[list[TraceTurnSpec]]:
    """Load custom JSONL trace sessions.

    Each JSON line should look like:
      {"turns": [{"delta_input_tokens": 2048, "target_output_tokens": 128, "delay_before_s": 0.2, "subagent_branches": 0}, ...]}
    or Weka-like {"turns": [{"input_tokens": ..., "output_tokens": ..., "delay_s": ...}]}.
    """
    sessions: list[list[TraceTurnSpec]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        raw_turns = obj.get("turns") or []
        prev_in = 0
        specs: list[TraceTurnSpec] = []
        for idx, item in enumerate(raw_turns):
            if "delta_input_tokens" in item:
                delta_in = max(64, int(item["delta_input_tokens"]))
            else:
                abs_in = max(64, int(item.get("input_tokens", 512)))
                delta_in = max(64, abs_in - prev_in)
                prev_in = abs_in
            out_tok = max(16, int(item.get("target_output_tokens", item.get("output_tokens", 128))))
            delay_s = max(0.0, float(item.get("delay_before_s", item.get("delay_s", 0.0))))
            branches = max(0, int(item.get("subagent_branches", 0)))
            specs.append(
                TraceTurnSpec(
                    turn_idx=idx,
                    delta_input_tokens=delta_in,
                    target_output_tokens=out_tok,
                    delay_before_s=delay_s,
                    subagent_branches=branches,
                )
            )
        if specs:
            sessions.append(specs)
    if not sessions:
        raise ValueError(f"No valid trace sessions found in {path}")
    return sessions


def build_profile_session(profile: AgentXProfile, rng: random.Random) -> list[TraceTurnSpec]:
    specs: list[TraceTurnSpec] = []
    for idx in range(profile.turns):
        if idx == 0:
            delta_in = profile.base_context_tokens
            delay_s = 0.0
        else:
            jitter = rng.uniform(0.85, 1.15)
            delta_in = max(128, int(profile.delta_tokens_per_turn * jitter))
            delay_s = profile.inter_turn_delay_s * rng.uniform(0.6, 1.4)
        branches = profile.subagent_fanout if idx in profile.subagent_turn_indices else 0
        specs.append(
            TraceTurnSpec(
                turn_idx=idx,
                delta_input_tokens=delta_in,
                target_output_tokens=profile.output_tokens_per_turn,
                delay_before_s=delay_s,
                subagent_branches=branches,
                subagent_delta_tokens=profile.subagent_delta_tokens,
                subagent_output_tokens=profile.subagent_output_tokens,
            )
        )
    return specs


def _deterministic_code_filler(target_tokens: int, seed_tag: str) -> str:
    """Synthesize deterministic code-like filler of roughly target_tokens (~1.35 tok/word)."""
    target_words = max(24, int(target_tokens / 1.35))
    vocab_lines = [
        "def schedule_replica(capacity: int, active: int, weight: int) -> int: return (active + 1) * 1000000 // (capacity * weight)",
        "async fn probe_backend(url: &str, expected_model: &str) -> Result<bool> { check_catalog(url, expected_model).await }",
        "struct KvBlockLease { block_hash: u64, prefix_len: usize, last_access_ns: u64, replica_id: String }",
        "// Tool output: 18 passed, 0 failed in 0.42s; cache hit ratio steady across warm decode turns.",
    ]
    lines: list[str] = [f"// [block_seed={seed_tag}]"]
    words = 2
    i = 0
    while words < target_words:
        line = vocab_lines[i % len(vocab_lines)]
        lines.append(f"/* {i:04d} */ {line}")
        words += len(line.split()) + 3
        i += 1
    return "\n".join(lines)


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.35))


@dataclass
class _TurnObservation:
    kind: str  # "cold", "warm", "subagent"
    est_prefix_tokens: int
    est_total_input_tokens: int
    result: ChatTurnResult


@dataclass
class _SessionRunStats:
    completed: bool
    observations: list[_TurnObservation] = field(default_factory=list)


async def _run_single_session(
    client: StarportClient,
    *,
    model: str,
    session_id: str,
    turns: list[TraceTurnSpec],
    delay_scale: float,
) -> _SessionRunStats:
    rid = hashlib.sha256(f"{session_id}-{time.time_ns()}".encode()).hexdigest()[:12]
    system_prompt = (
        f"[rid:{rid}] You are an autonomous software engineering agent analyzing a multi-module "
        "serving router codebase. Respond concisely with concrete technical summaries."
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    prefix_tokens = _estimate_tokens(system_prompt)
    observations: list[_TurnObservation] = []
    last_api_s = 0.0
    completed = True

    for spec in turns:
        if spec.turn_idx > 0 and spec.delay_before_s > 0 and delay_scale > 0:
            pause = max(0.0, spec.delay_before_s * delay_scale - last_api_s)
            if pause > 0:
                await asyncio.sleep(pause)

        delta_text = _deterministic_code_filler(
            spec.delta_input_tokens, f"{rid}-t{spec.turn_idx}"
        )
        user_content = (
            f"Turn {spec.turn_idx} repository context and tool trace:\n"
            f"{delta_text}\n\n"
            f"Summarize the active state in ~{spec.target_output_tokens} tokens."
        )
        delta_est = _estimate_tokens(user_content)
        messages.append({"role": "user", "content": user_content})

        shared_prefix = 0 if spec.turn_idx == 0 else prefix_tokens
        total_in_est = prefix_tokens + delta_est
        kind = "cold" if spec.turn_idx == 0 else "warm"

        res = await client.chat_completion(
            model=model,
            messages=list(messages),
            stream=True,
            temperature=0.0,
            max_tokens=spec.target_output_tokens,
        )
        last_api_s = res.elapsed_ms / 1000.0
        observations.append(
            _TurnObservation(
                kind=kind,
                est_prefix_tokens=shared_prefix,
                est_total_input_tokens=total_in_est,
                result=res,
            )
        )
        if not res.ok:
            completed = False
            break

        assistant_reply = res.content.strip() or f"Acknowledged turn {spec.turn_idx}."
        messages.append({"role": "assistant", "content": assistant_reply})
        prefix_tokens = total_in_est + _estimate_tokens(assistant_reply)

        if spec.subagent_branches > 0:
            parent_snapshot = list(messages)
            parent_prefix_tokens = prefix_tokens

            async def _run_branch(
                branch_idx: int,
                cur_spec: TraceTurnSpec = spec,
                snap: list[dict[str, Any]] = parent_snapshot,
                snap_prefix_tokens: int = parent_prefix_tokens,
            ) -> _TurnObservation:
                branch_body = _deterministic_code_filler(
                    cur_spec.subagent_delta_tokens,
                    f"{rid}-t{cur_spec.turn_idx}-sub{branch_idx}",
                )
                sub_msg = (
                    f"[subagent:{branch_idx}] Inspect the following diff shard independently:\n"
                    f"{branch_body}\n\nProvide a short verification note."
                )
                sub_msgs = [*snap, {"role": "user", "content": sub_msg}]
                sub_est = snap_prefix_tokens + _estimate_tokens(sub_msg)
                sub_res = await client.chat_completion(
                    model=model,
                    messages=sub_msgs,
                    stream=True,
                    temperature=0.0,
                    max_tokens=cur_spec.subagent_output_tokens,
                )
                return _TurnObservation(
                    kind="subagent",
                    est_prefix_tokens=snap_prefix_tokens,
                    est_total_input_tokens=sub_est,
                    result=sub_res,
                )

            sub_obs = await asyncio.gather(
                *(_run_branch(b) for b in range(spec.subagent_branches))
            )
            observations.extend(sub_obs)
            if any(not o.result.ok for o in sub_obs):
                completed = False

    return _SessionRunStats(completed=completed, observations=observations)


async def run_agentx_point(
    client: StarportClient,
    *,
    model: str,
    profile_name: str,
    concurrency: int,
    sessions_per_lane: int = 1,
    seed: int = 42,
    delay_scale: float = 1.0,
    custom_traces: list[list[TraceTurnSpec]] | None = None,
) -> AgentXPointResult:
    profile = BUILTIN_PROFILES.get(profile_name)
    if profile is None and custom_traces is None:
        raise ValueError(
            f"Unknown AgentX profile {profile_name!r}; choose from {sorted(BUILTIN_PROFILES)}"
        )

    rng = random.Random(seed + concurrency * 1009)
    total_sessions = concurrency * sessions_per_lane
    session_plans: list[tuple[str, list[TraceTurnSpec]]] = []
    for idx in range(total_sessions):
        if custom_traces is not None:
            plan = custom_traces[idx % len(custom_traces)]
        else:
            assert profile is not None
            plan = build_profile_session(profile, rng)
        session_plans.append((f"c{concurrency}-s{idx}", plan))

    queue: asyncio.Queue[tuple[str, list[TraceTurnSpec]]] = asyncio.Queue()
    for item in session_plans:
        queue.put_nowait(item)

    results: list[_SessionRunStats] = []
    t0 = time.perf_counter()

    async def _worker() -> None:
        while True:
            try:
                sid, plan = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            try:
                stats = await _run_single_session(
                    client,
                    model=model,
                    session_id=sid,
                    turns=plan,
                    delay_scale=delay_scale,
                )
                results.append(stats)
            finally:
                queue.task_done()

    await asyncio.gather(*(_worker() for _ in range(concurrency)))
    wall_time_s = max(1e-6, time.perf_counter() - t0)

    all_obs = [obs for s in results for obs in s.observations]
    sessions_completed = sum(1 for s in results if s.completed)
    successful = [o for o in all_obs if o.result.ok]
    failed = [o for o in all_obs if not o.result.ok]

    status_counts = Counter(str(o.result.status_code) for o in all_obs)
    incomplete_streams = sum(1 for o in all_obs if o.result.stream and not o.result.done_seen)
    payload_rejects = sum(1 for o in all_obs if o.result.status_code == 413)

    ttft_all = [o.result.ttft_ms for o in successful if o.result.ttft_ms is not None]
    ttft_cold = [
        o.result.ttft_ms for o in successful if o.kind == "cold" and o.result.ttft_ms is not None
    ]
    ttft_warm = [
        o.result.ttft_ms for o in successful if o.kind == "warm" and o.result.ttft_ms is not None
    ]
    ttft_sub = [
        o.result.ttft_ms for o in successful if o.kind == "subagent" and o.result.ttft_ms is not None
    ]
    tpots = [o.result.tpot_ms for o in successful if o.result.tpot_ms is not None]
    itls = [v for o in successful for v in o.result.itl_ms]
    interactivity = [
        o.result.interactivity_tok_s
        for o in successful
        if o.result.interactivity_tok_s is not None
    ]
    turn_lat = [o.result.elapsed_ms for o in successful]

    total_prompt_tokens = sum(o.result.prompt_tokens or 0 for o in successful)
    total_completion_tokens = sum(o.result.completion_tokens or 0 for o in successful)
    cached_reported_obs = [o for o in successful if o.result.cached_tokens_reported]
    total_cached_tokens = sum(o.result.cached_tokens or 0 for o in cached_reported_obs)

    est_shared = sum(o.est_prefix_tokens for o in all_obs)
    est_total_in = max(1, sum(o.est_total_input_tokens for o in all_obs))
    theoretical_hit = round(est_shared / est_total_in, 4)

    observed_hit: float | None = None
    if cached_reported_obs:
        denom = sum(o.result.prompt_tokens or 0 for o in cached_reported_obs)
        if denom > 0:
            observed_hit = round(total_cached_tokens / denom, 4)

    cold_sum = LatencySummary.from_values(ttft_cold)
    warm_sum = LatencySummary.from_values(ttft_warm)
    speedup: float | None = None
    if cold_sum.p50 and warm_sum.p50 and warm_sum.p50 > 0:
        speedup = round(cold_sum.p50 / warm_sum.p50, 2)

    max_req_bytes = max((o.result.request_bytes for o in all_obs), default=0)

    return AgentXPointResult(
        profile=profile_name,
        concurrency=concurrency,
        sessions_started=len(results),
        sessions_completed=sessions_completed,
        total_turns=len(all_obs),
        successful_turns=len(successful),
        failed_turns=len(failed),
        error_rate=round(len(failed) / max(1, len(all_obs)), 4),
        status_counts=dict(status_counts),
        incomplete_streams=incomplete_streams,
        payload_limit_rejects=payload_rejects,
        wall_time_s=round(wall_time_s, 3),
        ttft_all_ms=LatencySummary.from_values(ttft_all),
        ttft_cold_ms=cold_sum,
        ttft_warm_ms=warm_sum,
        ttft_subagent_ms=LatencySummary.from_values(ttft_sub),
        tpot_ms=LatencySummary.from_values(tpots),
        itl_ms=LatencySummary.from_values(itls),
        interactivity_tok_s=LatencySummary.from_values(interactivity),
        turn_latency_ms=LatencySummary.from_values(turn_lat),
        output_tok_s=round(total_completion_tokens / wall_time_s, 2),
        prompt_tok_s=round(total_prompt_tokens / wall_time_s, 2),
        total_prompt_tokens=total_prompt_tokens,
        total_completion_tokens=total_completion_tokens,
        total_cached_tokens=total_cached_tokens,
        cached_tokens_reported_turns=len(cached_reported_obs),
        theoretical_prefix_hit_rate=theoretical_hit,
        observed_cache_hit_rate=observed_hit,
        warm_cold_ttft_speedup=speedup,
        completed_sessions_per_min=round(sessions_completed * 60.0 / wall_time_s, 2),
        max_request_bytes=max_req_bytes,
        starport_body_limit_ratio=round(max_req_bytes / STARPORT_BODY_LIMIT_BYTES, 4),
    )


def _detect_knee(points: list[AgentXPointResult]) -> int | None:
    if not points:
        return None
    ordered = sorted(points, key=lambda p: p.concurrency)
    baseline = ordered[0]
    base_inter = baseline.interactivity_tok_s.p50 or 0.0
    knee: int | None = None
    for pt in ordered:
        if pt.error_rate > 0.02:
            break
        cur_inter = pt.interactivity_tok_s.p50 or 0.0
        if base_inter > 0 and cur_inter < base_inter * 0.60:
            break
        knee = pt.concurrency
    return knee


async def run_agentx_sweep(
    client: StarportClient,
    *,
    model: str,
    profile_name: str = "coding-session",
    concurrencies: list[int] | None = None,
    sessions_per_lane: int = 1,
    seed: int = 42,
    delay_scale: float = 1.0,
    trace_file: Path | None = None,
    starport_bin: Path | None = None,
    starport_gateway_dir: Path | None = None,
    metrics_ports: tuple[int, ...] = (),
) -> AgentXSuiteResult:
    concs = concurrencies or [1, 2, 4]
    if len(set(metrics_ports)) != len(metrics_ports):
        raise ValueError("duplicate metrics port")
    custom_traces = load_trace_specs(trace_file) if trace_file else None
    effective_name = trace_file.stem if trace_file else profile_name

    observe_cursor = 0
    if starport_bin and starport_gateway_dir:
        existing = query_starport_observe(starport_bin, starport_gateway_dir, after=0, last_only=True)
        observe_cursor = max((int(r["id"]) for r in existing), default=0)

    points: list[AgentXPointResult] = []
    for c in concs:
        before = [await asyncio.to_thread(xengine.snapshot, port) for port in metrics_ports]
        pt = await run_agentx_point(
            client,
            model=model,
            profile_name=effective_name,
            concurrency=c,
            sessions_per_lane=sessions_per_lane,
            seed=seed,
            delay_scale=delay_scale,
            custom_traces=custom_traces,
        )
        if metrics_ports:
            after = [await asyncio.to_thread(xengine.drained_snapshot, port) for port in metrics_ports]
            engines = [xengine.delta(a, b) for a, b in zip(before, after, strict=True)]
            if all(engine.get("idle") for engine in engines):
                raise ValueError("no XEngine activity during measurement")
            pt = replace(pt, xengine=engines)
        points.append(pt)

    observe_audit: dict[str, Any] | None = None
    if starport_bin and starport_gateway_dir:
        try:
            obs_rows = query_starport_observe(starport_bin, starport_gateway_dir, after=observe_cursor)
            observe_audit = summarize_observe_rows(
                obs_rows,
                expected_requests=sum(p.total_turns for p in points),
                expected_status_200=sum(p.status_counts.get("200", 0) for p in points),
                expected_prompt_tokens=sum(p.total_prompt_tokens for p in points),
                expected_completion_tokens=sum(p.total_completion_tokens for p in points),
            )
            if observe_audit["parity_ok"] and observe_audit["request_count_match"]:
                start = 0
                for index, point in enumerate(points):
                    end = start + point.total_turns
                    counts = Counter(row["replica"] for row in obs_rows[start:end])
                    points[index] = replace(point, replica_requests=dict(counts))
                    start = end
        except Exception as exc:
            observe_audit = {"parity_ok": False, "error": str(exc)}

    best_out = max((p.output_tok_s for p in points), default=0.0)
    inter_vals = [p.interactivity_tok_s.p50 for p in points if p.interactivity_tok_s.p50 is not None]
    best_inter = max(inter_vals) if inter_vals else None

    return AgentXSuiteResult(
        profile=effective_name,
        seed=seed,
        delay_scale=delay_scale,
        points=points,
        knee_concurrency=_detect_knee(points),
        best_output_tok_s=best_out,
        best_p50_interactivity_tok_s=best_inter,
        observe_audit=observe_audit,
    )
