"""Zero-dependency OpenAI-compatible 4-tool ReAct coding agent (read/write/edit/bash)."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any

from starport_eval.agents.base import AgentAdapter, AgentConfig
from starport_eval.client import StarportClient
from starport_eval.schema import AgentTaskOutcome, LatencySummary
from starport_eval.tasks import CodingTask

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact text `old_text` with `new_text` in a workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command inside the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
]


def _safe_resolve(workspace: Path, rel: str) -> Path:
    root = workspace.resolve()
    target = (root / rel).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"path escapes workspace: {rel}")
    return target


def _execute_tool(workspace: Path, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    try:
        if name == "read_file":
            p = _safe_resolve(workspace, str(args["path"]))
            return p.read_text(encoding="utf-8")[:32000], False
        if name == "write_file":
            p = _safe_resolve(workspace, str(args["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args["content"]), encoding="utf-8")
            return f"Wrote {len(str(args['content']))} bytes to {args['path']}", False
        if name == "edit_file":
            p = _safe_resolve(workspace, str(args["path"]))
            text = p.read_text(encoding="utf-8")
            old = str(args["old_text"])
            new = str(args["new_text"])
            if old not in text:
                return f"ERROR: old_text not found in {args['path']}", True
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
            return f"Updated {args['path']}", False
        if name == "bash":
            proc = subprocess.run(
                ["bash", "-lc", str(args["command"])],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=30,
            )
            out = (proc.stdout + proc.stderr)[:16000]
            return f"exit={proc.returncode}\n{out}", proc.returncode != 0
        return f"ERROR: unknown tool {name}", True
    except Exception as exc:
        return f"ERROR: {exc}", True


class BuiltinReActAdapter(AgentAdapter):
    name = "builtin"

    async def run_task(
        self,
        task: CodingTask,
        workspace: Path,
        config: AgentConfig,
    ) -> AgentTaskOutcome:
        t0 = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous coding agent working in an isolated workspace. "
                    "Use read_file, write_file, edit_file, and bash tools to inspect, fix, and verify the task. "
                    "Stop once all requested tests or artifacts pass."
                ),
            },
            {"role": "user", "content": task.prompt},
        ]

        turns = 0
        tool_calls = 0
        tool_errors = 0
        http_errors = 0
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        ttfts: list[float] = []
        tpots: list[float] = []
        inters: list[float] = []
        last_error: str | None = None

        async with StarportClient(
            base_url=config.base_url,
            api_key=config.api_key,
            ca_file=config.ca_file,
            insecure=config.insecure,
            timeout_s=float(config.timeout_s),
        ) as client:
            for _ in range(task.max_turns):
                turns += 1
                res = await client.chat_completion(
                    model=config.model,
                    messages=messages,
                    stream=True,
                    temperature=0.0,
                    max_tokens=config.max_tokens,
                    tools=TOOLS_SCHEMA,
                    tool_choice="auto",
                )
                prompt_tokens += res.prompt_tokens or 0
                completion_tokens += res.completion_tokens or 0
                cached_tokens += res.cached_tokens or 0
                if res.ttft_ms is not None:
                    ttfts.append(res.ttft_ms)
                if res.tpot_ms is not None:
                    tpots.append(res.tpot_ms)
                if res.interactivity_tok_s is not None:
                    inters.append(res.interactivity_tok_s)

                if not res.ok:
                    http_errors += 1
                    last_error = res.error or f"HTTP {res.status_code}"
                    break

                if not res.tool_calls:
                    messages.append({"role": "assistant", "content": res.content})
                    break

                assistant_calls: list[dict[str, Any]] = []
                tool_results: list[dict[str, Any]] = []
                for call in res.tool_calls:
                    tool_calls += 1
                    assistant_calls.append(
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments_raw},
                        }
                    )
                    if not call.json_valid or call.arguments_parsed is None:
                        tool_errors += 1
                        tool_out = f"ERROR: invalid JSON arguments: {call.arguments_raw[:200]}"
                    else:
                        tool_out, is_err = _execute_tool(workspace, call.name, call.arguments_parsed)
                        if is_err:
                            tool_errors += 1
                    tool_results.append(
                        {"role": "tool", "tool_call_id": call.id, "content": tool_out}
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": res.content or None,
                        "tool_calls": assistant_calls,
                    }
                )
                messages.extend(tool_results)

        wall_s = time.perf_counter() - t0
        passed, verifier_summary = task.verify(workspace)
        return AgentTaskOutcome(
            harness=self.name,
            task_id=task.task_id,
            passed=passed,
            verifier_summary=verifier_summary,
            exit_code=0 if http_errors == 0 else 1,
            wall_time_s=round(wall_s, 3),
            turns=turns,
            tool_calls=tool_calls,
            tool_errors=tool_errors,
            http_errors=http_errors,
            retries=0,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            ttft_ms=LatencySummary.from_values(ttfts),
            tpot_ms=LatencySummary.from_values(tpots),
            interactivity_tok_s=LatencySummary.from_values(inters),
            error=last_error,
        )
