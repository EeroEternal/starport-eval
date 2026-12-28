"""Frozen receipt and metric schemas for starport-eval."""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from starport_eval import SCHEMA_VERSION


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1.0 - weight) + ordered[hi] * weight


@dataclass(frozen=True)
class LatencySummary:
    count: int
    mean: float | None
    p50: float | None
    p90: float | None
    p95: float | None
    p99: float | None
    min: float | None
    max: float | None

    @classmethod
    def from_values(cls, values: list[float]) -> LatencySummary:
        clean = [float(v) for v in values if v is not None and math.isfinite(v)]
        if not clean:
            return cls(0, None, None, None, None, None, None, None)
        return cls(
            count=len(clean),
            mean=round(statistics.fmean(clean), 3),
            p50=round(percentile(clean, 50.0) or 0.0, 3),
            p90=round(percentile(clean, 90.0) or 0.0, 3),
            p95=round(percentile(clean, 95.0) or 0.0, 3),
            p99=round(percentile(clean, 99.0) or 0.0, 3),
            min=round(min(clean), 3),
            max=round(max(clean), 3),
        )


@dataclass(frozen=True)
class TargetMetadata:
    label: str
    model: str
    stack_layer: str  # e.g. "starport-gateway", "starport-node", "nebula", "xengine"
    hardware: str = "unknown"
    replicas: int = 1
    notes: str = ""


@dataclass(frozen=True)
class GateCheckResult:
    name: str
    passed: bool
    detail: str
    elapsed_ms: float
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class GateSuiteResult:
    passed: bool
    checks: list[GateCheckResult]
    elapsed_ms: float
    observe_audit: dict[str, Any] | None = None


@dataclass(frozen=True)
class AgentXPointResult:
    profile: str
    concurrency: int
    sessions_started: int
    sessions_completed: int
    total_turns: int
    successful_turns: int
    failed_turns: int
    error_rate: float
    status_counts: dict[str, int]
    incomplete_streams: int
    payload_limit_rejects: int
    wall_time_s: float
    ttft_all_ms: LatencySummary
    ttft_cold_ms: LatencySummary
    ttft_warm_ms: LatencySummary
    ttft_subagent_ms: LatencySummary
    tpot_ms: LatencySummary
    itl_ms: LatencySummary
    interactivity_tok_s: LatencySummary
    turn_latency_ms: LatencySummary
    output_tok_s: float
    prompt_tok_s: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    cached_tokens_reported_turns: int
    theoretical_prefix_hit_rate: float
    observed_cache_hit_rate: float | None
    warm_cold_ttft_speedup: float | None
    completed_sessions_per_min: float
    max_request_bytes: int
    starport_body_limit_ratio: float
    replica_requests: dict[str, int] | None = None
    xengine: list[dict[str, float] | dict[str, bool]] | None = None


@dataclass(frozen=True)
class AgentXSuiteResult:
    profile: str
    points: list[AgentXPointResult]
    knee_concurrency: int | None
    best_output_tok_s: float
    best_p50_interactivity_tok_s: float | None
    observe_audit: dict[str, Any] | None = None
    seed: int | None = None
    delay_scale: float | None = None


@dataclass(frozen=True)
class AgentTaskOutcome:
    harness: str
    task_id: str
    passed: bool
    verifier_summary: str
    exit_code: int
    wall_time_s: float
    turns: int
    tool_calls: int
    tool_errors: int
    http_errors: int
    retries: int
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    ttft_ms: LatencySummary
    tpot_ms: LatencySummary
    interactivity_tok_s: LatencySummary
    error: str | None = None


@dataclass(frozen=True)
class AgentHarnessSummary:
    harness: str
    concurrency: int
    tasks_total: int
    tasks_passed: int
    pass_rate: float
    total_wall_time_s: float
    mean_task_wall_s: float
    mean_turns: float
    total_tool_calls: int
    tool_error_rate: float
    total_http_errors: int
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    cache_hit_rate: float | None
    ttft_ms: LatencySummary
    tpot_ms: LatencySummary
    interactivity_tok_s: LatencySummary
    outcomes: list[AgentTaskOutcome]


@dataclass(frozen=True)
class VerdictFinding:
    severity: str  # "pass", "warn", "fail"
    category: str
    message: str


@dataclass(frozen=True)
class Scorecard:
    verdict: str  # "GOOD", "ACCEPTABLE_WITH_CAVEATS", "FAIL"
    score: int  # 0..100
    findings: list[VerdictFinding]


@dataclass(frozen=True)
class EvalReceipt:
    schema: str
    created_at: str
    target: TargetMetadata
    gate: GateSuiteResult | None = None
    agentx: AgentXSuiteResult | None = None
    agents: list[AgentHarnessSummary] = field(default_factory=list)
    scorecard: Scorecard | None = None

    @classmethod
    def create(
        cls,
        target: TargetMetadata,
        gate: GateSuiteResult | None = None,
        agentx: AgentXSuiteResult | None = None,
        agents: list[AgentHarnessSummary] | None = None,
        scorecard: Scorecard | None = None,
    ) -> EvalReceipt:
        return cls(
            schema=SCHEMA_VERSION,
            created_at=utc_now_iso(),
            target=target,
            gate=gate,
            agentx=agentx,
            agents=agents or [],
            scorecard=scorecard,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> dict[str, Any]:
        return json.loads(path.read_text(encoding="utf-8"))
