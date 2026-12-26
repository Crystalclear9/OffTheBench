"""Operate on the common ledger only. No scene code, inference calls or model judges."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import random
from statistics import mean

from .report import percentile, require, valid_time


def expand(template):
    """Repeat a fixed mix at deterministic or seeded open-loop arrival times."""
    plan = deepcopy(template)
    policy = plan.get("arrivals")
    if not policy:
        return plan
    rate, copies = policy["rate_per_s"], policy["repetitions"]
    require(valid_time(rate) and rate > 0 and type(copies) is int and copies >= 1, "bad arrival parameters")
    require(policy["kind"] in ("fixed", "poisson"), "expected fixed or poisson arrivals")
    rng = random.Random(policy.get("seed", 0))
    rows = plan["episodes"]
    require(0 < len(rows) * copies <= 10000, "arrival schedule too large or empty")
    require(len({s["episode_id"] for s in rows}) == len(rows), "duplicate template ID")
    plan["episodes"] = []
    t = 0.
    for i in range(copies):
        for row in rows:
            plan["episodes"].append(dict(deepcopy(row), episode_id=f"{i}-{row['episode_id']}", at_s=t))
            t += rng.expovariate(rate) if policy["kind"] == "poisson" else 1/rate
    plan["arrival_template"] = rows
    plan.pop("arrivals")
    plan["applied_arrivals"] = policy
    return plan


def timeline(start, end, events):
    # Count unions of intervals. Parallel members never multiply a wall-clock second.
    edges = defaultdict(Counter)
    edges[end]
    active = {}
    for e in sorted(events, key=lambda x: x["event_id"]):
        k = e["type"]
        if k in ("inference.request", "inference.end"):
            ref, stage, begin = e["request_id"], "model", k == "inference.request"
        elif k in ("tool.start", "tool.end", "tool.cancelled", "tool.obsolete"):
            ref, stage, begin = (e.get("member"), e.get("call_id")), "tool", k == "tool.start"
        else:
            continue
        t = min(end, e["t_s"])
        if begin:
            active[stage, ref] = t
        elif (stage, ref) in active:
            a = active.pop((stage, ref))
            edges[a][stage] += 1
            edges[t][stage] -= 1
    for (stage, _), a in active.items():
        edges[a][stage] += 1
    spans, counts = Counter(), Counter()
    for t, delta in sorted(edges.items()):
        key = ("both" if counts["tool"] else "model_only") if counts["model"] else (
               "tool_only" if counts["tool"] else "other")
        spans[key] += t - start
        counts.update(delta)
        start = t
    return dict(spans)


def dispatches(trace):
    """Only credit a delegation when both the native turn and call IDs agree."""
    starts = {e["request_id"]: e for e in trace if e["type"] == "inference.request"}
    links = defaultdict(list)
    for end in trace:
        if end["type"] != "inference.end":
            continue
        begin = starts[end["request_id"]]
        turn = begin.get("native", {}).get("turn")
        if turn:
            for call in end.get("tool_call_ids", ()):
                links[turn, call].append((begin, end))
    rows = []
    for event in trace:
        if event["type"] != "delegate.start":
            continue
        pairs = links[event.get("turn_id"), event.get("call")]
        row = dict(event=event["event_id"], lead_s=None)
        if len(pairs) == 1:
            begin, end = pairs[0]
            row.update(parent_start=begin["event_id"], parent_end=end["event_id"],
                       lead_s=end["t_s"]-event["t_s"])
        rows.append(row)
    return rows


def diagnose(plan, events, verdicts):
    slots = {s["episode_id"]: s for s in plan["episodes"]}
    results = {v["episode_id"]: v for v in verdicts}
    groups = defaultdict(list)
    for e in events:
        groups[e["episode_id"]].append(e)
    window = plan.get("need_window_s", 10)
    require(valid_time(window) and window > 0, "need_window_s must be positive")
    activities, demands = {}, []
    buckets = defaultdict(set)
    start, stop = min(s["at_s"] for s in slots.values()), max(s["at_s"] for s in slots.values())
    endings = sorted(v["terminal_s"] for v in results.values())
    for key, slot in slots.items():
        row = results[key]
        trace = groups[key]
        at, end = slot["at_s"], row["terminal_s"]
        due = at + slot.get("slo_s", slot["timeout_s"])
        used, opened, withdrawn = {}, {}, {}
        for e in sorted(trace, key=lambda x: x["event_id"]):
            if e["type"] == "need.open":
                opened[e["event_id"]] = e
            if e["type"] == "need.used":
                used.setdefault(e["need_event"], e)
            if e["type"] == "need.withdrawn" and "need_event" in e:
                withdrawn[e["need_event"]] = e
        for eid, e in opened.items():
            took = used.get(eid)
            t = e["t_s"]
            demands.append(dict(episode_id=key, trigger=e.get("trigger"), ref=e.get("ref"),
                                before_s=t-at, remaining_s=due-t,
                                disposition="used" if took else ("withdrawn" if eid in withdrawn else "unanswered"),
                                response_s=took["t_s"]-t if took else None,
                                after_use_s=row["available_s"]-took["t_s"]
                                if took and row.get("available_s") is not None else None,
                                follow_up_s=end-t, status=row["status"]))
            buckets[int((t-start)//window)].add(key)
        launched = next((e["t_s"] for e in trace if e["type"] == "task.arrived"), None)
        terminal = next((e["t_s"] for e in trace if e["type"] == "world.terminal"), None)
        visible = row.get("available_s")
        activities[key] = dict(scenario=slot["scenario"], case=slot["case_ref"], status=row["status"],
                               world_terminal_s=None if terminal is None else terminal-at,
                               world_to_delivery_s=None if terminal is None or visible is None else visible-terminal,
                               delivery_to_close_s=None if visible is None or row.get("closed_s") is None
                               else row["closed_s"]-visible,
                               dispatch_lag_s=None if launched is None else launched-at,
                               wait_s=None if row.get("available_s") is None else row["available_s"]-at,
                               elapsed_s=end-at, time_s=timeline(at,end,trace),
                               rejected_requests=sum(e["type"] == "gateway.rejected" for e in trace),
                               tool_calls=sum(e["type"] == "tool.start" for e in trace),
                               dispatches=dispatches(trace),
                               tool_results=dict(Counter(
                                   e.get("status") or ("ok" if e.get("ok") else "failed")
                                   for e in trace if e["type"] == "tool.end")),
                               roles=dict(Counter((e.get("native",{}).get("role") or e["member"])
                                     for e in trace if e["type"] == "inference.request")))
    arrivals = sorted(s["at_s"] for s in slots.values())
    from bisect import bisect_right
    backlog = [(t, bisect_right(arrivals,t)-bisect_right(endings,t)) for t in sorted(set(arrivals))]
    center = mean(t for t,_ in backlog)
    denom = sum((t-center)**2 for t,_ in backlog)
    slope = sum((t-center)*n for t,n in backlog)/denom if denom else None
    cleanup_issues = sorted({k for k, v in results.items() if v.get("cleanup_error")} |
                            {k for k, trace in groups.items() for e in trace if e["type"] in
                             ("resource.cancel_unconfirmed", "resource.cleanup_failed",
                              "audit.resource.cleanup_failed", "audit.resource.cancel_unconfirmed")})
    return dict(episodes=activities, needs=demands, cleanup_issues=cleanup_issues,
                drain_s=max(0.,endings[-1]-stop),
                backlog_at_arrivals=backlog, backlog_slope_per_s=slope, need_window_s=window,
                observed_need_windows=[dict(start_s=start+i*window, projects=len(keys),
                                             episodes=sorted(keys)) for i, keys in sorted(buckets.items())],
                audit_tail_s=max(0.,max(r.get("audit_ended_s",0) for r in results.values())-endings[-1]))


def capacity(batches, policy):
    """Require repeated, comparable load points. Natural demand windows are coverage only."""
    groups = defaultdict(list)
    signature = None
    require(type(policy["min_batches"]) is int and policy["min_batches"] >= 2, "repeat each load point")
    require(all(valid_time(policy[k]) and policy[k] <= 1 for k in ("min_quality","min_on_time")),
            "invalid quality threshold")
    require(valid_time(policy["max_drain_s"]) and valid_time(policy["max_backlog_slope_per_s"]),
            "invalid stability threshold")
    for plan, report, diagnostic in batches:
        require(plan.get("profile","live") == "live" and plan["mode"] == "online", "online model batches only")
        settings = plan.get("applied_arrivals")
        require(isinstance(settings, dict), "capacity requires an expanded arrival schedule")
        require(valid_time(settings.get("rate_per_s")) and settings["rate_per_s"] > 0, "invalid load point")
        stamp = {k:v for k,v in plan.items() if k not in
                 {"run_id","clock_id","episodes","applied_arrivals"}}
        # The template predates case validation. Compare the resolved inputs too,
        # so identical names cannot hide different data versions or task budgets.
        work = [{k: v for k,v in slot.items() if k not in ("episode_id","at_s")}
                for slot in plan["episodes"]]
        mark = json.dumps([stamp, work, settings["kind"],settings["repetitions"]], sort_keys=True)
        require(signature is None or signature == mark, "different system or workload")
        signature = mark
        rate = settings["rate_per_s"]
        score = report["online_total"]
        slope = diagnostic["backlog_slope_per_s"]
        require(score["slo_cases"] == score["offered"] and slope is not None,
                "need SLOs on all episodes and distinct arrival times")
        ok = (score["accepted"]/score["offered"] >= policy["min_quality"]
              and score["on_time_fraction"] >= policy["min_on_time"]
              and slope <= policy["max_backlog_slope_per_s"]
              and diagnostic["drain_s"] <= policy["max_drain_s"]
              and not report["without_model_requests"] and not report["missing_close"]
              and not diagnostic.get("cleanup_issues"))
        for name, threshold in policy.get("scene_min_on_time",{}).items():
            require(valid_time(threshold) and threshold <= 1 and name in report["online_by_scene"],
                    f"invalid or absent scene in policy: {name}")
            ok = ok and report["online_by_scene"][name]["on_time_fraction"] >= threshold
        groups[rate].append(dict(run=plan["run_id"], passed=ok, on_time=score["on_time_fraction"],
                                 backlog_slope=slope, drain_s=diagnostic["drain_s"]))
    require(groups, "no batches")
    highest = first_stop = None
    points = []
    for rate, runs in sorted(groups.items()):
        require(len({r["run"] for r in runs}) == len(runs), "duplicate runs")
        status = ("insufficient" if len(runs)<policy["min_batches"] else
                  "pass" if all(r["passed"] for r in runs) else "fail")
        points.append(dict(rate_per_s=rate,status=status,batches=runs))
        if first_stop is None:
            if status == "pass":
                highest = rate
            else:
                first_stop = rate
    return dict(highest_contiguous_pass_per_s=highest, first_unverified_rate_per_s=first_stop,
                points=points, policy=policy)
