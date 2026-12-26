"""Align timestamped GPU and engine observations with the online project window."""

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .workload import percentiles

STAMP = re.compile(r"\d{10,}(?:\.\d+)?")
GPU = re.compile(r"([0-9]{1,7}|\[N/A\]),\s*(100|[0-9]{1,2}|\[N/A\])")
METRIC = re.compile(r"(\w+:\w+)(\{.*\})?\s+(\S+)(?:\s+\d+)?")
ENGINE_FIELDS = {
    **{"sglang:" + key: key for key in (
        "num_running_reqs", "num_queue_reqs", "gen_throughput", "cache_hit_rate", "token_usage",
        "cpu_cache_hit_rate", "hicache_hit_rate", "prefix_cache_hit_rate",
    )},
    "vllm:num_requests_running": "num_running_reqs",
    "vllm:num_requests_waiting": "num_queue_reqs",
    "vllm:kv_cache_usage_perc": "kv_cache_usage",
    "vllm:gpu_cache_usage_perc": "kv_cache_usage",
    "vllm:prefix_cache_hits": "prefix_cache_hits",
    "vllm:prefix_cache_queries": "prefix_cache_queries",
    "vllm:gpu_prefix_cache_hits": "prefix_cache_hits",
    "vllm:gpu_prefix_cache_queries": "prefix_cache_queries",
}


CACHE_COUNTERS = ("prefix_cache_hits", "prefix_cache_queries")
ADDITIVE = {"num_running_reqs", "num_queue_reqs", "gen_throughput", *CACHE_COUNTERS}


def samples(lines):
    """Sum counts across ranks and average gauge fractions within each scrape."""
    row = None
    series = defaultdict(dict)

    def snapshot():
        for key, values in series.items():
            row[key] = (sum if key in ADDITIVE else mean)(values.values())
        # Keep rank identity until deltas are computed. A reset on one rank
        # can be hidden by a simultaneous increase on another.
        if any(key in series for key in CACHE_COUNTERS):
            row["cache_series"] = {key: series[key] for key in CACHE_COUNTERS}
        return row

    for line in lines:
        line = line.strip()
        if STAMP.fullmatch(line):
            if row is not None:
                yield snapshot()
            row = {"time_s": float(line)}
            series.clear()
        elif row is not None and len(row) == 1 and not series and (match := GPU.fullmatch(line)):
            for field, raw in zip(("memory_mib", "gpu_util_pct"), match.groups(), strict=True):
                if raw.isdigit():
                    row[field] = int(raw)
        elif row is not None and (match := METRIC.fullmatch(line)):
            metric, labels, raw = match.groups()
            key = ENGINE_FIELDS.get(metric.removesuffix("_total"))
            if not key:
                continue
            if labels in series.get(key, {}):
                raise ValueError("Expected one engine value per metric and label set")
            value = float(raw)
            if math.isfinite(value):
                series[key][labels] = value
    if row is not None:
        yield snapshot()


def cache_window(rows):
    """Sum paired counters only over observed intervals within the online window."""
    hits = queries = intervals = 0
    previous = {}
    for row in rows:
        cache = row.get("cache_series", {})
        h, q = (cache.get(key, {}) for key in CACHE_COUNTERS)
        current = {rank: (h[rank], q[rank]) for rank in h.keys() & q.keys()}
        for rank in current.keys() & previous.keys():
            dh = current[rank][0] - previous[rank][0]
            dq = current[rank][1] - previous[rank][1]
            if 0 <= dh <= dq:
                hits += dh
                queries += dq
                intervals += 1
        previous = current
    if intervals:
        return dict(hits=hits, queries=queries, hit_rate=hits / queries if queries else None,
                    rank_intervals=intervals)


def align(events, observations):
    """Each sample describes the service as a whole, even during overlapping runs."""
    start = next((e["time_ns"] for e in events if e["event"] == "arrival"), None)
    if start is None:
        start = next((e["time_ns"] for e in events if e["event"] == "start"), None)
    end = next((e["time_ns"] for e in events if e["event"] == "research_end"), None)
    if start is None or end is None or end <= start:
        raise ValueError("A complete timestamped online window is required")
    selected = [x for x in observations if start / 1e9 <= x["time_s"] < end / 1e9]
    measures = defaultdict(list)
    for row in selected:
        for key, value in row.items():
            if key not in ("time_s", "cache_series", *CACHE_COUNTERS):
                measures[key].append(value)
    result = dict(
        scope="service",
        start_ns=start,
        end_ns=end,
        samples=len(selected),
        metrics={k: dict(**percentiles(selected, k), mean=mean(v), maximum=max(v))
                 for k, v in measures.items()},
    )
    if cache := cache_window(selected):
        result["prefix_cache"] = cache
    return result


def read_telemetry(run, path):
    with (run / "events.jsonl").open() as stream, path.open() as log:
        return align(list(map(json.loads, stream)), samples(log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    result = read_telemetry(args.run, args.log)
    print(json.dumps(result, indent=2, allow_nan=False))
