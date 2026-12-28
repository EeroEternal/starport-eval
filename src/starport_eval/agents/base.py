"""Shared agent adapter contract, environment sanitizer, and concurrent runner."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from starport_eval.schema import AgentHarnessSummary, AgentTaskOutcome, LatencySummary
from starport_eval.tasks import CodingTask

PROXY_ENV_KEYS = (
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
)


def clean_subprocess_env(
    *,
    api_key: str | None = None,
    ca_file: Path | None = None,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build subprocess env with TLS CA wiring and proxy vars scrubbed for direct Starport access."""
    env = dict(os.environ)
    for k in PROXY_ENV_KEYS:
        env.pop(k, None)
    if api_key:
        env["STARPORT_API_KEY"] = api_key
    if ca_file is not None:
        env["NODE_EXTRA_CA_CERTS"] = str(ca_file.resolve())
        env["SSL_CERT_FILE"] = str(ca_file.resolve())
    if extra:
        env.update(extra)
    return env


@dataclass(frozen=True)
class AgentConfig:
    base_url: str
    model: str
    api_key: str | None = None
    ca_file: Path | None = None
    insecure: bool = False
    context_window: int = 128000
    max_tokens: int = 4096
    timeout_s: int = 180
    binary: str | None = None


class AgentAdapter(ABC):
    name: str

    @abstractmethod
    async def run_task(
        self,
        task: CodingTask,
        workspace: Path,
        config: AgentConfig,
    ) -> AgentTaskOutcome:
        """Execute `task` inside `workspace` against the endpoint described in `config`."""


async def run_agent_suite(
    adapter: AgentAdapter,
    *,
    tasks: list[CodingTask],
    config: AgentConfig,
    concurrency: int = 1,
    repeats: int = 1,
) -> AgentHarnessSummary:
    work_items: list[tuple[int, CodingTask]] = []
    for rep in range(repeats):
        for task in tasks:
            work_items.append((rep, task))

    sem = asyncio.Semaphore(max(1, concurrency))
    outcomes: list[AgentTaskOutcome] = []
    suite_t0 = time.perf_counter()

    async def _execute_one(rep_idx: int, task: CodingTask) -> AgentTaskOutcome:
        async with sem:
            with tempfile.TemporaryDirectory(
                prefix=f"sp-eval-{adapter.name}-{task.task_id}-r{rep_idx}-"
            ) as tmp:
                ws = Path(tmp)
                task.setup(ws)
                return await adapter.run_task(task, ws, config)

    outcomes = list(await asyncio.gather(*(_execute_one(r, t) for r, t in work_items)))
    suite_wall_s = max(1e-6, time.perf_counter() - suite_t0)

    passed = sum(1 for o in outcomes if o.passed)
    total = len(outcomes)
    total_tools = sum(o.tool_calls for o in outcomes)
    total_tool_errs = sum(o.tool_errors for o in outcomes)
    total_http_errs = sum(o.http_errors for o in outcomes)
    total_prompt = sum(o.prompt_tokens for o in outcomes)
    total_comp = sum(o.completion_tokens for o in outcomes)
    total_cached = sum(o.cached_tokens for o in outcomes)

    all_ttft = [o.ttft_ms.p50 for o in outcomes if o.ttft_ms.p50 is not None]
    all_tpot = [o.tpot_ms.p50 for o in outcomes if o.tpot_ms.p50 is not None]
    all_inter = [
        o.interactivity_tok_s.p50 for o in outcomes if o.interactivity_tok_s.p50 is not None
    ]

    cache_hit: float | None = None
    if total_prompt > 0 and total_cached > 0:
        cache_hit = round(total_cached / total_prompt, 4)

    return AgentHarnessSummary(
        harness=adapter.name,
        concurrency=concurrency,
        tasks_total=total,
        tasks_passed=passed,
        pass_rate=round(passed / max(1, total), 4),
        total_wall_time_s=round(suite_wall_s, 3),
        mean_task_wall_s=round(sum(o.wall_time_s for o in outcomes) / max(1, total), 3),
        mean_turns=round(sum(o.turns for o in outcomes) / max(1, total), 2),
        total_tool_calls=total_tools,
        tool_error_rate=round(total_tool_errs / max(1, total_tools), 4),
        total_http_errors=total_http_errs,
        total_prompt_tokens=total_prompt,
        total_completion_tokens=total_comp,
        total_cached_tokens=total_cached,
        cache_hit_rate=cache_hit,
        ttft_ms=LatencySummary.from_values(all_ttft),
        tpot_ms=LatencySummary.from_values(all_tpot),
        interactivity_tok_s=LatencySummary.from_values(all_inter),
        outcomes=outcomes,
    )
