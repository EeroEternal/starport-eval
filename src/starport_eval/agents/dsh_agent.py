"""Real DeepSeek Harness (`dsh`) adapter targeting Starport HTTPS endpoints."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from starport_eval.agents.base import AgentAdapter, AgentConfig, clean_subprocess_env
from starport_eval.client import normalize_api_base
from starport_eval.schema import AgentTaskOutcome, LatencySummary
from starport_eval.tasks import CodingTask


def build_dsh_patch(config: AgentConfig) -> list[dict[str, Any]]:
    """Build a Cordis patch overlay routing dsh headless strictly to Starport."""
    return [
        {
            "id": "llm-pi-ai",
            "config": {
                "providers": {
                    "starport": {
                        "displayName": "Starport",
                        "apiKeyEnv": "STARPORT_API_KEY",
                        "api": "openai-completions",
                        "baseURL": normalize_api_base(config.base_url),
                        "models": [
                            {
                                "id": config.model,
                                "contextWindow": config.context_window,
                                "maxTokens": config.max_tokens,
                            }
                        ],
                    }
                }
            },
        },
        {
            "id": "agent-default-model",
            "config": {
                "provider": "starport",
                "model": config.model,
            },
        },
        {
            "id": "auxiliary-model",
            "config": {
                "model": {
                    "provider": "starport",
                    "model": config.model,
                },
            },
        },
        {
            "id": "session-title-llm",
            "disabled": True,
        },
    ]


class DshAgentAdapter(AgentAdapter):
    name = "dsh"

    async def run_task(
        self,
        task: CodingTask,
        workspace: Path,
        config: AgentConfig,
    ) -> AgentTaskOutcome:
        dsh_bin = config.binary or shutil.which("dsh")
        if not dsh_bin:
            return AgentTaskOutcome(
                harness=self.name,
                task_id=task.task_id,
                passed=False,
                verifier_summary="dsh binary not found on PATH",
                exit_code=127,
                wall_time_s=0.0,
                turns=0,
                tool_calls=0,
                tool_errors=0,
                http_errors=0,
                retries=0,
                prompt_tokens=0,
                completion_tokens=0,
                cached_tokens=0,
                ttft_ms=LatencySummary.from_values([]),
                tpot_ms=LatencySummary.from_values([]),
                interactivity_tok_s=LatencySummary.from_values([]),
                error="dsh binary not found",
            )

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="sp-eval-dsh-home-") as dsh_home_str:
            dsh_home = Path(dsh_home_str)
            patch_path = dsh_home / "starport.patch.yml"
            patch_path.write_text(
                yaml.safe_dump(build_dsh_patch(config), sort_keys=False),
                encoding="utf-8",
            )

            env = clean_subprocess_env(
                api_key=config.api_key or "starport-local",
                ca_file=config.ca_file,
                extra={
                    "DSH_HOME": str(dsh_home),
                    "NODE_TLS_REJECT_UNAUTHORIZED": "0" if config.insecure else "1",
                },
            )
            if not config.insecure:
                env.pop("NODE_TLS_REJECT_UNAUTHORIZED", None)

            cmd = [
                dsh_bin,
                "--profile",
                "headless",
                "--patch",
                str(patch_path),
                "--json",
                "--permission-mode",
                "workspace-write",
                "--approval-policy",
                "never",
                task.prompt,
            ]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(workspace),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            turns = 0
            tool_calls = 0
            tool_errors = 0
            http_errors = 0
            retries = 0
            prompt_tokens = 0
            completion_tokens = 0
            cached_tokens = 0
            ttfts: list[float] = []
            tpots: list[float] = []
            inters: list[float] = []
            last_error: str | None = None

            step_start_t: float | None = None
            step_first_delta_t: float | None = None
            step_last_delta_t: float | None = None
            step_deltas = 0

            async def _read_stdout() -> None:
                nonlocal turns, tool_calls, tool_errors, http_errors, retries
                nonlocal prompt_tokens, completion_tokens, cached_tokens, last_error
                nonlocal step_start_t, step_first_delta_t, step_last_delta_t, step_deltas
                assert proc.stdout is not None
                while True:
                    raw = await proc.stdout.readline()
                    if not raw:
                        break
                    now = time.perf_counter()
                    line = raw.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    etype = str(ev.get("type") or ev.get("event") or "")
                    phase = str(ev.get("phase") or "")
                    payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else ev

                    if (
                        (etype == "status" and phase == "step_start")
                        or etype in ("step/start", "turn_start", "step.start", "llm/start")
                    ):
                        turns += 1
                        step_start_t = now
                        step_first_delta_t = None
                        step_last_delta_t = None
                        step_deltas = 0
                    elif (
                        etype in ("text", "thinking", "reasoning", "tool_call")
                        or any(k in etype for k in ("delta", "chunk"))
                    ):
                        step_deltas += 1
                        if step_first_delta_t is None:
                            step_first_delta_t = now
                            if step_start_t is not None:
                                ttfts.append((now - step_start_t) * 1000.0)
                        step_last_delta_t = now
                        if etype == "tool_call":
                            tool_calls += 1
                    elif any(
                        k in etype for k in ("tool/start", "tool.start", "tool_execution_start")
                    ):
                        tool_calls += 1
                    elif etype == "tool_result" or any(
                        k in etype for k in ("tool/end", "tool.end", "tool_execution_end")
                    ):
                        if (
                            payload.get("isError")
                            or payload.get("error")
                            or payload.get("status") == "error"
                        ):
                            tool_errors += 1
                    elif "retry" in etype:
                        retries += 1
                    elif "error" in etype or ev.get("error"):
                        http_errors += 1
                        last_error = str(ev.get("error") or payload.get("message") or etype)

                    usage = _extract_dsh_usage(ev)
                    if usage:
                        in_tok, out_tok, c_tok = usage
                        prompt_tokens += in_tok
                        completion_tokens += out_tok
                        cached_tokens += c_tok
                        if turns == 0:
                            turns = 1
                        if (
                            step_start_t is not None
                            and out_tok > 0
                            and etype == "status"
                            and phase == "step_end"
                        ):
                            step_elapsed_ms = (now - step_start_t) * 1000.0
                            if step_first_delta_t is None:
                                ttfts.append(step_elapsed_ms)
                            elif out_tok > 1 and now > step_first_delta_t:
                                tpot = ((now - step_first_delta_t) * 1000.0) / (out_tok - 1)
                                if tpot > 0:
                                    tpots.append(tpot)
                                    inters.append(1000.0 / tpot)

            stderr_bytes = b""
            try:
                _, stderr_bytes = await asyncio.wait_for(
                    asyncio.gather(_read_stdout(), proc.stderr.read() if proc.stderr else _empty_bytes()),
                    timeout=float(min(task.timeout_s, config.timeout_s)),
                )
                exit_code = await proc.wait()
            except TimeoutError:
                proc.kill()
                await proc.wait()
                exit_code = 124
                last_error = f"dsh timed out after {min(task.timeout_s, config.timeout_s)}s"

            if exit_code != 0 and not last_error:
                stderr_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                last_error = stderr_txt[-400:] if stderr_txt else f"dsh exited {exit_code}"

        wall_s = time.perf_counter() - t0
        passed, verifier_summary = task.verify(workspace)
        return AgentTaskOutcome(
            harness=self.name,
            task_id=task.task_id,
            passed=passed,
            verifier_summary=verifier_summary,
            exit_code=exit_code,
            wall_time_s=round(wall_s, 3),
            turns=turns,
            tool_calls=tool_calls,
            tool_errors=tool_errors,
            http_errors=http_errors,
            retries=retries,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            ttft_ms=LatencySummary.from_values(ttfts),
            tpot_ms=LatencySummary.from_values(tpots),
            interactivity_tok_s=LatencySummary.from_values(inters),
            error=last_error,
        )


def _extract_dsh_usage(ev: dict[str, Any]) -> tuple[int, int, int] | None:
    """Extract (prompt_tokens, completion_tokens, cached_tokens) from a dsh JSON event."""
    candidates = [ev.get("usage")]
    if isinstance(ev.get("payload"), dict):
        candidates.append(ev["payload"].get("usage"))
    if isinstance(ev.get("message"), dict):
        candidates.append(ev["message"].get("usage"))
    for u in candidates:
        if not isinstance(u, dict):
            continue
        raw_in = int(u.get("inputTokens") or u.get("prompt_tokens") or u.get("input") or 0)
        out_tok = int(u.get("outputTokens") or u.get("completion_tokens") or u.get("output") or 0)
        cache_tok = int(
            u.get("cacheReadTokens")
            or u.get("cacheReadInputTokens")
            or u.get("cacheRead")
            or u.get("cached_tokens")
            or (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or 0
        )
        # dsh reports non-cached inputTokens separately from cacheReadTokens
        total_prompt = raw_in + cache_tok if "cacheReadTokens" in u else raw_in
        if total_prompt > 0 or out_tok > 0:
            return total_prompt, out_tok, cache_tok
    return None


async def _empty_bytes() -> bytes:
    return b""
