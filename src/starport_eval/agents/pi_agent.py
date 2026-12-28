"""Real Pi Coding Agent (pi.dev) adapter targeting Starport HTTPS endpoints."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any

from starport_eval.agents.base import AgentAdapter, AgentConfig, clean_subprocess_env
from starport_eval.client import normalize_api_base
from starport_eval.schema import AgentTaskOutcome, LatencySummary
from starport_eval.tasks import CodingTask


def build_pi_models_json(config: AgentConfig) -> dict[str, Any]:
    return {
        "providers": {
            "starport": {
                "baseUrl": normalize_api_base(config.base_url),
                "api": "openai-completions",
                "apiKey": "$STARPORT_API_KEY" if config.api_key else "starport-local",
                "authHeader": True,
                "models": [
                    {
                        "id": config.model,
                        "name": config.model,
                        "contextWindow": config.context_window,
                        "maxTokens": config.max_tokens,
                        "cost": {
                            "input": 0,
                            "output": 0,
                            "cacheRead": 0,
                            "cacheWrite": 0,
                        },
                    }
                ],
            }
        }
    }


class PiAgentAdapter(AgentAdapter):
    name = "pi"

    async def run_task(
        self,
        task: CodingTask,
        workspace: Path,
        config: AgentConfig,
    ) -> AgentTaskOutcome:
        pi_bin = config.binary or shutil.which("pi")
        if not pi_bin:
            return AgentTaskOutcome(
                harness=self.name,
                task_id=task.task_id,
                passed=False,
                verifier_summary="pi binary not found on PATH",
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
                error="pi binary not found",
            )

        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="sp-eval-pi-agentdir-") as agent_dir_str:
            agent_dir = Path(agent_dir_str)
            (agent_dir / "models.json").write_text(
                json.dumps(build_pi_models_json(config), indent=2), encoding="utf-8"
            )
            env = clean_subprocess_env(
                api_key=config.api_key or "starport-local",
                ca_file=config.ca_file,
                extra={
                    "NODE_TLS_REJECT_UNAUTHORIZED": "0" if config.insecure else "1",
                },
            )
            if not config.insecure:
                env.pop("NODE_TLS_REJECT_UNAUTHORIZED", None)

            cmd = [
                pi_bin,
                "--agent-dir",
                str(agent_dir),
                "--no-session",
                "--no-extensions",
                "--no-skills",
                "--no-mcp",
                "--no-context-files",
                "--no-prompt-templates",
                "--no-themes",
                "--mode",
                "json",
                "-p",
                "--provider",
                "starport",
                "--model",
                config.model,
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

            turn_start_t: float | None = None
            turn_first_delta_t: float | None = None
            turn_last_delta_t: float | None = None
            turn_delta_events = 0

            async def _read_stdout() -> None:
                nonlocal turns, tool_calls, tool_errors, http_errors, retries
                nonlocal prompt_tokens, completion_tokens, cached_tokens, last_error
                nonlocal turn_start_t, turn_first_delta_t, turn_last_delta_t, turn_delta_events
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
                    etype = ev.get("type")
                    if etype == "turn_start":
                        turns += 1
                        turn_start_t = now
                        turn_first_delta_t = None
                        turn_last_delta_t = None
                        turn_delta_events = 0
                    elif etype == "message_update":
                        ae = ev.get("assistantMessageEvent") or {}
                        atype = ae.get("type", "")
                        if atype in ("text_delta", "thinking_delta", "toolcall_delta"):
                            turn_delta_events += 1
                            if turn_first_delta_t is None:
                                turn_first_delta_t = now
                                if turn_start_t is not None:
                                    ttfts.append((now - turn_start_t) * 1000.0)
                            turn_last_delta_t = now
                        elif atype == "error":
                            http_errors += 1
                            last_error = str(ae.get("error") or "pi stream error")
                    elif etype == "message_end":
                        msg = ev.get("message") or {}
                        if msg.get("role") == "assistant":
                            usage = msg.get("usage") or {}
                            in_tok = int(usage.get("input") or 0)
                            cache_r = int(usage.get("cacheRead") or 0)
                            out_tok = int(usage.get("output") or 0)
                            prompt_tokens += in_tok + cache_r
                            cached_tokens += cache_r
                            completion_tokens += out_tok
                            decode_n = max(out_tok - 1, turn_delta_events - 1)
                            if (
                                turn_first_delta_t is not None
                                and turn_last_delta_t is not None
                                and decode_n > 0
                                and turn_last_delta_t > turn_first_delta_t
                            ):
                                tpot = ((turn_last_delta_t - turn_first_delta_t) * 1000.0) / decode_n
                                tpots.append(tpot)
                                inters.append(1000.0 / tpot)
                            if msg.get("stopReason") == "error" or msg.get("errorMessage"):
                                http_errors += 1
                                last_error = str(msg.get("errorMessage") or "assistant error")
                    elif etype == "tool_execution_start":
                        tool_calls += 1
                    elif etype == "tool_execution_end":
                        if ev.get("isError"):
                            tool_errors += 1
                    elif etype == "agent_end":
                        if ev.get("willRetry"):
                            retries += 1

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
                last_error = f"pi timed out after {min(task.timeout_s, config.timeout_s)}s"

            if exit_code != 0 and not last_error:
                stderr_txt = stderr_bytes.decode("utf-8", errors="replace").strip()
                last_error = stderr_txt[-400:] if stderr_txt else f"pi exited {exit_code}"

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


async def _empty_bytes() -> bytes:
    return b""
