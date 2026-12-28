"""Deterministic coding & agentic benchmark tasks with programmatic verifiers."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    title: str
    prompt: str
    setup: Callable[[Path], None]
    verify: Callable[[Path], tuple[bool, str]]
    max_turns: int = 12
    timeout_s: int = 180


def _run_unittest(workspace: Path, test_file: str) -> tuple[bool, str]:
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", test_file, "-v"],
        cwd=str(workspace),
        capture_output=True,
        text=True,
        timeout=30,
    )
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
    summary = "; ".join(
        line.strip() for line in tail if line.strip() and not set(line.strip()) <= {"-"}
    )
    return proc.returncode == 0, summary or f"exit={proc.returncode}"


# --- Task 1: Token-bucket rate limiter bugfix ---


def _setup_token_bucket(ws: Path) -> None:
    (ws / "rate_limiter.py").write_text(
        '''"""Sliding-window & token-bucket limiter for inference tenants."""

from __future__ import annotations


class TokenBucket:
    def __init__(self, capacity: float, refill_per_sec: float, now: float = 0.0) -> None:
        if capacity <= 0 or refill_per_sec <= 0:
            raise ValueError("capacity and refill_per_sec must be positive")
        self.capacity = float(capacity)
        self.refill_per_sec = float(refill_per_sec)
        self.tokens = float(capacity)
        self.last_ts = float(now)

    def allow(self, cost: float, now: float) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        elapsed = now - self.last_ts
        # BUG 1: negative elapsed (clock skew) subtracts tokens instead of clamping to 0
        # BUG 2: refill does not cap tokens at self.capacity
        self.tokens += elapsed * self.refill_per_sec
        self.last_ts = now
        if self.tokens > cost:  # BUG 3: should allow when self.tokens >= cost
            self.tokens -= cost
            return True
        return False
''',
        encoding="utf-8",
    )
    (ws / "test_rate_limiter.py").write_text(
        '''import unittest
from rate_limiter import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def test_exact_capacity_allowed(self):
        b = TokenBucket(capacity=4.0, refill_per_sec=1.0, now=10.0)
        self.assertTrue(b.allow(4.0, now=10.0))
        self.assertFalse(b.allow(0.1, now=10.0))

    def test_refill_capped_at_capacity(self):
        b = TokenBucket(capacity=5.0, refill_per_sec=2.0, now=0.0)
        self.assertTrue(b.allow(3.0, now=0.0))
        # After 100s, bucket must cap at 5.0, not 202.0
        self.assertFalse(b.allow(6.0, now=100.0))
        self.assertTrue(b.allow(5.0, now=100.0))
        self.assertFalse(b.allow(0.5, now=100.0))

    def test_clock_skew_does_not_drain_tokens(self):
        b = TokenBucket(capacity=4.0, refill_per_sec=1.0, now=20.0)
        self.assertTrue(b.allow(2.0, now=15.0))
        self.assertTrue(b.allow(2.0, now=20.0))

    def test_fractional_refill(self):
        b = TokenBucket(capacity=2.0, refill_per_sec=0.5, now=0.0)
        self.assertTrue(b.allow(2.0, now=0.0))
        self.assertFalse(b.allow(1.0, now=1.0))
        self.assertTrue(b.allow(1.0, now=2.0))


if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )


def _verify_token_bucket(ws: Path) -> tuple[bool, str]:
    return _run_unittest(ws, "test_rate_limiter.py")


# --- Task 2: SSE frame reassembly & usage tracker ---


def _setup_sse_parser(ws: Path) -> None:
    (ws / "sse_parser.py").write_text(
        '''"""Incremental SSE parser for OpenAI-compatible streaming responses."""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class SseTracker:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    content_parts: list[str] = field(default_factory=list)
    done: bool = False
    _buf: bytearray = field(default_factory=bytearray)

    def feed(self, chunk: bytes) -> None:
        # BUG: splits directly on chunk without buffering partial lines across feeds,
        # and does not handle CRLF or data: [DONE] cleanly.
        text = chunk.decode("utf-8", errors="ignore")
        for line in text.split("\\n"):
            if line.startswith("data: "):
                payload = line[6:]
                if payload == "[DONE]":
                    self.done = True
                    continue
                obj = json.loads(payload)
                if "usage" in obj and obj["usage"]:
                    self.prompt_tokens = obj["usage"].get("prompt_tokens")
                    self.completion_tokens = obj["usage"].get("completion_tokens")
                for c in obj.get("choices") or []:
                    delta = c.get("delta") or {}
                    if delta.get("content"):
                        self.content_parts.append(delta["content"])

    @property
    def content(self) -> str:
        return "".join(self.content_parts)
''',
        encoding="utf-8",
    )
    (ws / "test_sse_parser.py").write_text(
        '''import unittest
from sse_parser import SseTracker


class TestSseTracker(unittest.TestCase):
    def test_byte_by_byte_crlf_and_usage(self):
        raw = (
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}\\r\\n\\r\\n'
            b'data: {"choices":[{"delta":{"content":"lo"}}]}\\n\\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":19,"completion_tokens":4}}\\r\\n\\r\\n'
            b'data: [DONE]\\r\\n\\r\\n'
        )
        tracker = SseTracker()
        for i in range(0, len(raw), 3):
            tracker.feed(raw[i : i + 3])
        self.assertEqual(tracker.content, "Hello")
        self.assertEqual(tracker.prompt_tokens, 19)
        self.assertEqual(tracker.completion_tokens, 4)
        self.assertTrue(tracker.done)

    def test_ignores_comments_and_malformed_json(self):
        raw = (
            b': keep-alive\\n\\n'
            b'data: {not-valid-json}\\n'
            b'data:{"choices":[{"delta":{"content":"OK"}}]}\\n'
            b'data: [DONE]\\n'
        )
        tracker = SseTracker()
        tracker.feed(raw)
        self.assertEqual(tracker.content, "OK")
        self.assertTrue(tracker.done)


if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )


def _verify_sse_parser(ws: Path) -> tuple[bool, str]:
    return _run_unittest(ws, "test_sse_parser.py")


# --- Task 3: Multi-file weighted replica router ---


def _setup_multi_file_router(ws: Path) -> None:
    (ws / "models.py").write_text(
        '''from __future__ import annotations
from dataclasses import dataclass


@dataclass
class Replica:
    replica_id: str
    model: str
    capacity: int
    active: int
    weight: int = 100
    ready: bool = True
''',
        encoding="utf-8",
    )
    (ws / "router.py").write_text(
        '''from __future__ import annotations
from models import Replica


def select_replica(replicas: list[Replica], model: str) -> Replica | None:
    """Select the best ready replica below capacity for `model`.

    Must minimize (active + 1) / (capacity * weight).
    Tie-break deterministically by lowest replica_id.
    Return None if no eligible replica exists.
    """
    # TODO: currently picks the first replica blindly without checking readiness,
    # capacity, model match, or weighted load score.
    return replicas[0] if replicas else None
''',
        encoding="utf-8",
    )
    (ws / "test_router.py").write_text(
        '''import unittest
from models import Replica
from router import select_replica


class TestRouter(unittest.TestCase):
    def test_filters_model_ready_and_capacity(self):
        reps = [
            Replica("r1", "other", capacity=4, active=0, weight=100, ready=True),
            Replica("r2", "qwen", capacity=4, active=0, weight=100, ready=False),
            Replica("r3", "qwen", capacity=2, active=2, weight=100, ready=True),
            Replica("r4", "qwen", capacity=4, active=1, weight=100, ready=True),
        ]
        chosen = select_replica(reps, "qwen")
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen.replica_id, "r4")

    def test_weighted_load_prefers_higher_capacity_and_weight(self):
        reps = [
            Replica("small", "qwen", capacity=4, active=0, weight=100),
            Replica("large", "qwen", capacity=16, active=0, weight=100),
        ]
        self.assertEqual(select_replica(reps, "qwen").replica_id, "large")

        reps2 = [
            Replica("slow", "qwen", capacity=4, active=0, weight=100),
            Replica("fast", "qwen", capacity=4, active=0, weight=120),
        ]
        self.assertEqual(select_replica(reps2, "qwen").replica_id, "fast")

    def test_deterministic_tie_break(self):
        reps = [
            Replica("z-node", "qwen", capacity=4, active=1, weight=100),
            Replica("a-node", "qwen", capacity=4, active=1, weight=100),
        ]
        self.assertEqual(select_replica(reps, "qwen").replica_id, "a-node")

    def test_none_when_saturated(self):
        reps = [Replica("r1", "qwen", capacity=2, active=2, weight=100)]
        self.assertIsNone(select_replica(reps, "qwen"))


if __name__ == "__main__":
    unittest.main()
''',
        encoding="utf-8",
    )


def _verify_multi_file_router(ws: Path) -> tuple[bool, str]:
    return _run_unittest(ws, "test_router.py")


# --- Task 4: Log forensics needle across multi-file telemetry shards ---


def _setup_log_forensics(ws: Path) -> None:
    logs_dir = ws / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    for shard in range(1, 9):
        lines: list[str] = []
        for idx in range(60):
            rep = f"rep-{(shard + idx) % 4 + 1:02d}"
            status = 200
            elapsed = 120 + (idx % 35)
            if shard == 6 and idx in (17, 23, 31, 44):
                rep = "rep-07-faulty"
                status = 502
                elapsed = 4800 + idx * 10
            lines.append(
                json.dumps(
                    {
                        "schema": "starport.v1",
                        "id": shard * 1000 + idx,
                        "replica": rep,
                        "status": status,
                        "elapsed_ms": elapsed,
                        "prompt": 4096,
                        "completion": 128,
                    }
                )
            )
        (logs_dir / f"observe_shard_{shard:02d}.jsonl").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )
    (ws / "README.md").write_text(
        "# Telemetry Audit\n\n"
        "Inspect all JSONL files under `logs/` and identify the single replica that produced HTTP 502 errors.\n"
        "Write `report.json` in the workspace root with exact keys:\n"
        '  {"faulty_replica": "<replica_id>", "error_502_count": <int>, "max_error_elapsed_ms": <int>}\n',
        encoding="utf-8",
    )


def _verify_log_forensics(ws: Path) -> tuple[bool, str]:
    report_path = ws / "report.json"
    if not report_path.exists():
        return False, "report.json was not created"
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"invalid report.json: {exc}"
    expected = {
        "faulty_replica": "rep-07-faulty",
        "error_502_count": 4,
        "max_error_elapsed_ms": 5240,
    }
    ok = (
        data.get("faulty_replica") == expected["faulty_replica"]
        and data.get("error_502_count") == expected["error_502_count"]
        and data.get("max_error_elapsed_ms") == expected["max_error_elapsed_ms"]
    )
    return ok, f"got={data}, expected={expected}"


BUILTIN_TASKS: dict[str, CodingTask] = {
    "bugfix_token_bucket": CodingTask(
        task_id="bugfix_token_bucket",
        title="Fix TokenBucket rate limiter edge cases",
        prompt=(
            "Inspect `rate_limiter.py` and `test_rate_limiter.py`. "
            "Run the unit tests, fix all bugs in `rate_limiter.py` without modifying `test_rate_limiter.py`, "
            "and verify that `python3 -m unittest test_rate_limiter.py -v` passes completely."
        ),
        setup=_setup_token_bucket,
        verify=_verify_token_bucket,
        max_turns=10,
    ),
    "sse_frame_reassembly": CodingTask(
        task_id="sse_frame_reassembly",
        title="Fix incremental SSE frame and usage parser",
        prompt=(
            "Inspect `sse_parser.py` and `test_sse_parser.py`. "
            "Fix `sse_parser.py` so partial chunk boundaries, CRLF endings, SSE comments, malformed JSON frames, "
            "usage extraction, and `[DONE]` termination all work cleanly. "
            "Do not edit `test_sse_parser.py`, and verify `python3 -m unittest test_sse_parser.py -v` passes."
        ),
        setup=_setup_sse_parser,
        verify=_verify_sse_parser,
        max_turns=10,
    ),
    "multi_file_router_weight": CodingTask(
        task_id="multi_file_router_weight",
        title="Implement weighted capacity-aware replica selection",
        prompt=(
            "Read `models.py`, `router.py`, and `test_router.py`. "
            "Implement `select_replica` in `router.py` to satisfy the docstring and all tests in `test_router.py`. "
            "Do not modify `test_router.py`. Run `python3 -m unittest test_router.py -v` to confirm."
        ),
        setup=_setup_multi_file_router,
        verify=_verify_multi_file_router,
        max_turns=10,
    ),
    "log_forensics_needle": CodingTask(
        task_id="log_forensics_needle",
        title="Find faulty Starport replica across telemetry log shards",
        prompt=(
            "Read `README.md` and inspect all telemetry shards in `logs/`. "
            "Identify the faulty replica with HTTP 502 errors, count its 502 responses, find its maximum "
            "`elapsed_ms` among those 502 responses, and write `report.json` in the workspace root."
        ),
        setup=_setup_log_forensics,
        verify=_verify_log_forensics,
        max_turns=10,
    ),
}


def select_tasks(task_ids: list[str] | None = None) -> list[CodingTask]:
    if not task_ids or task_ids == ["all"]:
        return list(BUILTIN_TASKS.values())
    selected: list[CodingTask] = []
    for tid in task_ids:
        if tid not in BUILTIN_TASKS:
            raise ValueError(f"Unknown task {tid!r}; available: {sorted(BUILTIN_TASKS)}")
        selected.append(BUILTIN_TASKS[tid])
    return selected
