"""Read only unlabelled XEngine metrics in the isolated benchmark namespace."""

import math
import time
from http.client import HTTPConnection

APC = ("prefix_cache_hits_total", "prefix_cache_queries_total", "prefix_cache_evictions_total")
SPEC = ("spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total")
REQUIRED = ("num_preemptions_total", "step_prefill_uncached_tokens_total",
            "step_prefill_cached_tokens_total", "step_decode_tokens_total", "step_duration_seconds_total")
COUNTERS = REQUIRED + APC + SPEC
GAUGES = ("kv_cache_usage_perc", "num_requests_running", "num_requests_waiting")


class BusyEngine(ValueError):
    """Final stream bytes can precede release of the last scheduler slot."""


def parse_metrics(body: str) -> dict[str, float]:
    values = {}
    for line in body.splitlines():
        name, _, raw = line.partition(" ")
        key = name.removeprefix("xengine:")
        if key == name or key not in COUNTERS + GAUGES:
            continue
        value = float(raw)
        if key in values or not math.isfinite(value) or value < 0:
            raise ValueError("invalid XEngine metric")
        values[key] = value
    if not values.keys() >= set(REQUIRED + GAUGES):
        raise ValueError("missing XEngine metrics")
    for group in (APC, SPEC):
        if values.keys() & set(group) and not values.keys() >= set(group):
            raise ValueError("partial XEngine metric group")
    if values["num_requests_running"] or values["num_requests_waiting"]:
        raise BusyEngine("XEngine must be idle at measurement boundaries")
    return values


def snapshot(port: int) -> dict[str, float]:
    if not 1 <= port <= 65535:
        raise ValueError("invalid XEngine port")
    conn = HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        conn.request("GET", "/metrics")
        resp = conn.getresponse()
        if resp.status != 200:
            raise ValueError("XEngine metrics unavailable")
        return parse_metrics(resp.read(2**20).decode())
    finally:
        conn.close()


def delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float] | dict[str, bool]:
    if before.keys() != after.keys():
        raise ValueError("XEngine metrics changed during measurement")
    diff = {key: after[key] - before[key] for key in COUNTERS if key in before}
    if not any(diff.values()):
        return {"idle": True}
    if min(diff.values()) < 0 or diff["step_duration_seconds_total"] <= 0:
        raise ValueError("XEngine counters reset or inactive")
    if SPEC[0] in diff and diff["spec_decode_num_accepted_tokens_total"] > diff["spec_decode_num_draft_tokens_total"]:
        raise ValueError("inconsistent speculative counters")
    return dict(diff, kv_before=before["kv_cache_usage_perc"], kv_after=after["kv_cache_usage_perc"])


def drained_snapshot(port: int) -> dict[str, float]:
    for _ in range(10):
        try:
            return snapshot(port)
        except BusyEngine:
            time.sleep(0.05)
    return snapshot(port)
