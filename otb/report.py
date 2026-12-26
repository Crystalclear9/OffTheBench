"""Validation and per-scene summaries. No client or engine dependencies."""
import math
from collections import Counter, defaultdict


def require(ok, why):
    if not ok:
        raise ValueError(why)


def percentile(values, p):
    return sorted(values)[math.ceil(p * len(values)) - 1] if values else None


def valid_time(t):
    return type(t) in (int, float) and math.isfinite(t) and t >= 0


def validate_plan(plan):
    mode = plan["mode"]
    require(mode in {"online", "replay"}, "unknown execution mode")
    for field in ("run_id", "clock_id", "service_id"):
        require(isinstance(plan[field], str) and plan[field].strip(), f"missing {field}")
    slots = {}
    for x in plan["episodes"]:
        k = x["episode_id"]
        require(isinstance(k, str) and k and k not in slots, f"duplicate or invalid episode {k}")
        for field in ("scenario", "case_ref"):
            require(isinstance(x[field], str) and x[field].strip(), f"invalid {field} for {k}")
        require(valid_time(x["at_s"]), f"invalid schedule for {k}")
        require(isinstance(x.get("options", {}), dict), f"invalid options for {k}")
        if "cohort" in x:
            require(isinstance(x["cohort"], str) and x["cohort"].strip(), f"invalid cohort for {k}")
        for field in ("timeout_s", "slo_s"):
            if field in x:
                require(valid_time(x[field]) and x[field] > 0, f"invalid {field} for {k}")
        slots[k] = x
    require(slots, "empty plan")
    return slots


def check_batch(plan, events, verdicts, *, legacy_tool_times=False):
    """Validate the shared timeline. A historical run need not have all markers."""
    slots = validate_plan(plan)
    run, mode = plan["run_id"], plan["mode"]
    groups = sorted({s["scenario"] for s in slots.values()})

    def identity(x):
        k = x["episode_id"]
        require(k in slots and x["run_id"] == run, f"unplanned episode {k}")
        require(x["clock_id"] == plan["clock_id"], f"mixed clocks for {k}")
        require(x.get("scenario", slots[k]["scenario"]) == slots[k]["scenario"], f"wrong scene for {k}")
        return k

    results = {}
    for v in verdicts:
        k = identity(v)
        require(k not in results, f"duplicate terminal record {k}")
        at, end = slots[k]["at_s"], v["terminal_s"]
        require(valid_time(end) and at <= end, f"terminal time for {k}")
        if v.get("closed_s") is not None:
            require(valid_time(v["closed_s"]) and end <= v["closed_s"], f"close time for {k}")
        success = "accepted" if mode == "online" else "replayed"
        require(v["status"] in {success, "incomplete", "timeout", "error", "rejected",
                                "cancelled", "unverified"}, f"invalid outcome for {k}")
        if v["status"] == success:
            require(v.get("evidence_ref"), f"missing evidence reference for {k}")
            if mode == "online":
                require(valid_time(v.get("available_s")) and at <= v["available_s"] <= end,
                        f"missing or invalid user-visible time for {k}")
        results[k] = v
    require(results.keys() == slots.keys(), f"missing terminal records: {sorted(slots.keys()-results.keys())}")

    seen, spans, needs, used = set(), defaultdict(dict), {}, {}
    req_meta, first, last = {}, {}, {}
    members, tools = defaultdict(set), defaultdict(list)
    audit_requests = Counter()
    tool_times = defaultdict(list)
    for e in events:
        k = identity(e)
        event_key = k, e["event_id"]
        require(event_key not in seen, f"duplicate event {event_key}")
        seen.add(event_key)
        t, kind = e["t_s"], e["type"]
        require(valid_time(t) and slots[k]["at_s"] <= t, f"event time for {k}")
        closed = results[k].get("closed_s")
        require(closed is None or t <= closed, f"event after close for {k}")
        if kind in {"need.open", "need.used"}:
            require(t <= results[k]["terminal_s"], f"collaboration after terminal event for {k}")
        if kind == "need.open":
            needs[event_key] = t
        if kind == "need.used":
            ref = k, e["need_event"]
            used[ref] = min(used.get(ref, t), t)
        slot_request = k, e.get("request_id")
        if kind == "audit.inference.request":
            audit_requests[k] += 1
        if kind == "inference.request":
            req_meta[slot_request] = e
        if kind == "inference.first_delta":
            first[slot_request] = t
        if kind == "inference.end":
            last[slot_request] = e
        if kind == "member.join":
            members[k].add(e.get("member", e.get("player")))
        if kind in ("tool.start", "tool.end", "tool.obsolete", "tool.cancelled"):
            tool_times[k].append(e)
        if kind == "tool.end":
            tools[k].append(e)
        if kind not in {"inference.request", "inference.end"}:
            continue
        require(e["service_id"] == plan["service_id"], f"unexpected service for {k}")
        request = k, e["request_id"]
        require(e["request_id"] not in ("", None) and kind not in spans[request],
                f"duplicate or missing request key {request}")
        spans[request][kind] = t

    # Tool labels may be reused for retries and independently by different agents.
    tool_latencies = defaultdict(list)
    for k, trace in tool_times.items():
        if legacy_tool_times:
            # Read-only compatibility with archived, unversioned reports. Reproduce
            # the original last-start calculation exactly before replacing it.
            starts = {e.get("call_id"): e["t_s"] for e in trace if e["type"] == "tool.start"}
            for e in tools[k]:
                start = starts.get(e.get("call_id"))
                if start is not None and start <= e["t_s"]:
                    tool_latencies[k].append(e["t_s"] - start)
            continue
        active_tools = {}
        for e in sorted(trace, key=lambda x: x["event_id"]):
            ref = e.get("member"), e.get("call_id")
            if e["type"] == "tool.start":
                active_tools[ref] = e["t_s"]
            else:
                start = active_tools.pop(ref, None)
                if start is not None and e["type"] == "tool.end" and e["t_s"] >= start:
                    tool_latencies[k].append(e["t_s"] - start)

    changes = defaultdict(Counter)
    counts = Counter()
    for (k, rid), span in spans.items():
        require(len(span) == 2, f"unpaired request {k}/{rid}")
        start, end = span["inference.request"], span["inference.end"]
        require(start <= end, f"reversed request {k}/{rid}")
        scene = slots[k]["scenario"]
        changes[start][scene] += 1
        changes[end][scene] -= 1
        counts[k] += 1
    # Half-open intervals. Multiple requests of one scene never multiply elapsed time.
    active, overlaps = Counter(), Counter()
    previous = 0.0
    for t, delta in sorted(changes.items()):
        present = sorted(s for s in active if active[s] > 0)
        if present and t > previous:
            overlaps["+".join(present)] += t - previous
        active.update(delta)
        previous = t
    require(all(n in needs and t >= needs[n] for n, t in used.items()), "unmatched need.used")
    window = max(v["terminal_s"] for v in results.values()) - min(s["at_s"] for s in slots.values())

    def stats(keys):
        latency = {k: results[k]["available_s"] - slots[k]["at_s"] for k in keys
                   if results[k]["status"] == "accepted"}
        eligible = [k for k in keys if "slo_s" in slots[k]]
        on_time = sum(k in latency and latency[k] <= slots[k]["slo_s"] for k in eligible)
        response = [used[n] - t for n, t in needs.items() if n[0] in keys and n in used]
        req = [rid for rid in spans if rid[0] in keys]
        ttf = [first[rid] - req_meta[rid]["t_s"] for rid in req if rid in first]
        durations = [last[rid]["t_s"] - req_meta[rid]["t_s"] for rid in req]
        usage = [last[rid] for rid in req if "completion_tokens" in last[rid]]
        tools_done = [e for k in keys for e in tools[k]]
        tool_wait = [e["queue_s"] for e in tools_done if "queue_s" in e]
        need_keys = {k for k,_ in needs if k in keys}
        due = [k for k in eligible if k in need_keys]
        return {
            "offered": len(keys), "accepted": len(latency), "model_requests": sum(counts[k] for k in keys),
            "accepted_per_s": len(latency) / window if window else None,
            "accepted_p50_s": percentile(latency.values(), .50),
            "accepted_p95_s": percentile(latency.values(), .95),
            "slo_cases": len(eligible), "on_time": on_time,
            "on_time_fraction": on_time / len(eligible) if eligible else None,
            "needs": sum(n[0] in keys for n in needs), "used": len(response),
            "episodes_with_needs": len(need_keys), "with_need_slo_cases": len(due),
            "with_need_on_time": sum(k in latency and latency[k] <= slots[k]["slo_s"] for k in due),
            "with_need_on_time_fraction": (sum(k in latency and latency[k] <= slots[k]["slo_s"] for k in due)
                                             / len(due) if due else None),
            "used_p95_s": percentile(response, .95),
            "requests_per_s": len(req) / window if window else None,
            "request_p95_s": percentile(durations, .95),
            "first_delta_p95_s": percentile(ttf, .95), "first_delta_observed": len(ttf),
            "request_outcomes": dict(Counter(last[r].get("outcome","unknown") for r in req)),
            "audit_model_requests": sum(audit_requests[k] for k in keys),
            "usage_observed": len(usage),
            "observed_completion_tokens": sum(e["completion_tokens"] for e in usage) if usage else None,
            "observed_prompt_tokens": (sum(e["prompt_tokens"] for e in usage)
                                       if usage and all("prompt_tokens" in e for e in usage) else None),
            "observed_cached_tokens": (sum(e["cached_tokens"] for e in usage)
                                       if usage and all("cached_tokens" in e for e in usage) else None),
            "tool_completions": len(tools_done), "tool_queue_p95_s": percentile(tool_wait,.95),
            "member_joins": sum(len(members[k]) for k in keys),
            "tool_total_p95_s": percentile([t for k in keys for t in tool_latencies[k]], .95),
            "used_p50_s": percentile(response, .50),
        }

    by_scene = {}
    if mode == "online":
        for scene in groups:
            keys = {k for k, x in slots.items() if x["scenario"] == scene}
            labels = sorted({slots[k]["cohort"] for k in keys if "cohort" in slots[k]})
            by_scene[scene] = stats(keys)
            by_scene[scene]["cohorts"] = {
                label: stats({k for k in keys if slots[k].get("cohort") == label}) for label in labels
            }
    fixed = None
    if mode == "replay":
        fixed = {"expected_requests": sum(plan.get("replay_expected", {}).values()),
                 "observed_requests": len(spans),
                 "succeeded": sum(e.get("outcome") == "ok" for e in last.values()),
                 "unresolved_edges": plan.get("unresolved_edges", {}),
                 "request_p95_s": percentile([p["inference.end"] - p["inference.request"]
                                              for p in spans.values()], .95),
                 "requests_per_s": len(spans)/window if window else None}
        for key, field in (("prompt","prompt_tokens"), ("output","completion_tokens")):
            pairs = [(e["expected_" + key], e[field]) for e in last.values()
                     if e.get("expected_" + key) is not None and e.get(field) is not None]
            fixed[key + "_checked"] = len(pairs)
            fixed[key + "_length_matches"] = sum(x == y for x, y in pairs)
    return {
        "batch_seconds": window, "online_by_scene": by_scene, "replay": fixed,
        "run_id": run, "mode": mode, "episodes": len(slots), "model_requests": len(spans),
        "outcomes_by_scene": {s: dict(Counter(results[k]["status"] for k, x in slots.items()
                                              if x["scenario"] == s)) for s in groups},
        "without_model_requests": sorted(slots.keys() - counts.keys()),
        "missing_close": sorted(k for k, x in results.items() if x.get("closed_s") is None),
        "exclusive_gateway_seconds": {k: round(t, 9) for k, t in sorted(overlaps.items())},
        "all_planned_scenes_overlap_s": round(overlaps.get("+".join(groups), 0.0), 9)
                                       if len(groups) > 1 else None,
        "profile": plan.get("profile", "live"),
        "online_total": stats(set(slots)) if mode == "online" else None,
        "settled_s": max(v.get("closed_s") or v["terminal_s"] for v in results.values()),
    }
