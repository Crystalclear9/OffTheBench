"""Join an OpenCode or live project's events to observed HTTP attempts."""

import argparse
import json
import math
from collections import Counter, defaultdict, deque
from pathlib import Path

from .assessment import MECHANISMS, contribution_groups, verdict_error
from .evidence import save


def phases(events, *, controlled=False, mechanisms=MECHANISMS):
    # Parallel tools belong to the same model turn. Sessions progress independently.
    active, labels, calls = {}, {}, defaultdict(Counter)
    revising = set()
    for event in events:
        kind, member = event["event"], event["member"]
        key = event.get("turn_id") or active.get(member)
        stage = "revision" if member in revising else "research"
        if kind == "review_complete":
            if event.get("issues", True):
                revising.add("lead")
        elif kind == "reopen_member" and "lead" in revising:
            revising.add(member)
        elif kind == "opencode_turn":
            key = active[member] = event["turn_id"]
            labels[key] = "compaction" if event["agent"] == "compaction" else stage
        elif kind == "inference_start":
            key = event["request"]
            labels[key] = (member if member in {"reviewer", "judge"}
                           else event.get("purpose") or stage)
        elif kind in ("inference_end", "invalid_response"):
            key = active[member] = event["request"]
            if member not in {"reviewer", "judge"}:
                if kind == "invalid_response":
                    labels[key] = "response_format"
                elif event.get("action", {}).get("tool"):
                    calls[key]["tools"] += 1
            if member == "judge" and verdict_error(event.get("action", {}), controlled=controlled, mechanisms=mechanisms):
                labels[event["request"]] = "judge_format"
        elif kind == "judge_format_error" and member in active:
            labels[active[member]] = "judge_format"
        elif kind == "review_correction":
            labels[active[member]] = "review_format"
        elif kind in ("opencode_tool", "opencode_task_start"):
            calls[key]["tools"] += 1
            if kind == "opencode_task_start" and event.get("resume") and "lead" in revising:
                revising.add(event.get("task_id"))
        elif kind in ("opencode_tool_error", "action_error"):
            calls[key]["errors"] += 1
        elif kind in ("manuscript_error", "response_error", "review_joined", "collaboration_error"):
            calls[key][kind] += 1
    for key, c in calls.items():
        if key not in labels or labels[key] == "response_format" or not c["errors"]:
            continue
        if c["errors"] != c["tools"]:
            labels[key] = "mixed"
        elif c["manuscript_error"] and c["manuscript_error"] + c["review_joined"] == c["tools"]:
            labels[key] = "preflight"
        elif c["response_error"] == c["tools"]:
            labels[key] = "response_format"
        elif c["collaboration_error"] == c["tools"]:
            labels[key] = "collaboration_error"
        elif not (c["manuscript_error"] or c["response_error"]):
            labels[key] = "tool_error"
        else:
            labels[key] = "mixed"
    return labels


def classify(row, labels):
    if row.get("cancelled"):
        return "cancelled"
    if row.get("status") != 200 or any(
        row.get(k) for k in ("upstream_error", "stream_error", "parse_error")
    ):
        return "service_error"
    if not row.get("done"):
        return "incomplete"
    return labels.get(row.get("turn_id") or row["request_id"], "unmatched")


def totals(rows):
    usage = [r["usage"] for r in rows if r.get("usage")]
    cached = [(u.get("prompt_tokens_details") or {}).get("cached_tokens") for u in usage]
    measured = [v for v in cached if v is not None]
    prompts = [u["prompt_tokens"] for u in usage if u.get("prompt_tokens") is not None]
    outputs = [u["completion_tokens"] for u in usage if u.get("completion_tokens") is not None]
    return dict(
        attempts=len(rows),
        usage_reports=len(usage),
        prompt_reports=len(prompts),
        completion_reports=len(outputs),
        prompt_tokens=sum(prompts) if prompts else None,
        completion_tokens=sum(outputs) if outputs else None,
        cache_reports=len(measured),
        cached_tokens=sum(measured) if measured else None,
    )


def percentiles(rows, field):
    values = sorted(r[field] for r in rows if r.get(field) is not None)
    result = {"n": len(values)}
    for p in (50, 90, 99):
        result[f"p{p}"] = values[math.ceil(p * len(values) / 100) - 1] if values else None
    return result


def service_metrics(rows):
    """Keep usage coverage and report observed successful stream latencies."""
    stats = totals(rows)
    complete = [r for r in rows if r.get("done") and r.get("status") == 200
                and not any(r.get(k) for k in ("cancelled", "upstream_error", "stream_error", "parse_error"))]
    stats["completed"] = len(complete)
    for field in ("ttft_s", "tpot_estimate_s", "elapsed_s"):
        stats[field] = percentiles(complete, field)
    stats["cached_input_share"] = None
    if stats["prompt_tokens"] and stats["cache_reports"] == stats["prompt_reports"] == len(rows):
        stats["cached_input_share"] = stats["cached_tokens"] / stats["prompt_tokens"]
    return stats


def online_window(events, rows, live, *, complete):
    """Partition project wall time by requests and experiment calls in flight."""
    end = next((e for e in events if e["event"] == "research_end"), {})
    duration = end.get("research_s")
    if not duration or "time_ns" not in end:
        return None
    window = dict(seconds=duration)
    if not complete:
        return window
    if live["attempts"] == live["completion_reports"] and live["attempts"]:
        window["output_tokens_per_s"] = live["completion_tokens"] / duration
    if live["cached_input_share"] is not None:
        window["uncached_input_tokens"] = live["prompt_tokens"] - live["cached_tokens"]

    # HTTP starts are wall-clock milliseconds. The experiment spans include queue time.
    origin_ms = end["time_ns"] / 1e6 - duration * 1000
    edges = [(duration, 0, 0)]
    for row in rows:
        if row.get("started_ms") is None or row.get("elapsed_s") is None:
            return window
        start = (row["started_ms"] - origin_ms) / 1000
        stop = min(duration, start + row["elapsed_s"])
        if stop > max(0, start):
            edges.extend([(max(0, start), 1, 0), (stop, -1, 0)])
    for e in events:
        if e["event"] == "research_end":
            break
        if e["event"] in {"tool_start", "tool_end", "tool_obsolete", "tool_cancelled"}:
            at = (e["time_ns"] - end["time_ns"]) / 1e9 + duration
            edges.append((min(duration, max(0, at)), 0, 1 if e["event"] == "tool_start" else -1))

    states = {(False, False): "neither", (True, False): "request_only",
              (False, True): "experiment_only", (True, True): "both"}
    times = dict.fromkeys(states.values(), 0.0)
    requests = tools = previous = 0
    for at, dr, dt in sorted(edges):
        key = states[bool(requests), bool(tools)]
        times[key] += at - previous
        requests += dr
        tools += dt
        previous = at
    # The final edge clips experiments that finish or cancel after research_end.
    if tools >= 0:
        window["in_flight_s"] = times
        if tools:
            window["open_experiments_at_end"] = tools
    return window


def sandbox_metrics(events):
    """Keep delivery failures distinct from the cost of discarded work."""
    finished, cancelled, obsolete = [], [], []
    invalid = set()
    for e in events:
        kind = e["event"]
        if kind == "evaluation_start":
            break
        if kind == "tool_end":
            finished.append(e)
        elif kind == "tool_cancelled":
            cancelled.append(e)
        elif kind == "tool_obsolete":
            obsolete.append(e)
        elif kind == "invalidate":
            invalid.update(e["affected"])

    def usage(rows):
        measured = [e for e in rows if "cpu_s" in e]
        return dict(count=len(rows), measured=len(measured),
                    cpu_s=round(sum(e["cpu_s"] for e in measured), 6) if measured else None,
                    peak_rss_kib=max((e["peak_rss_kib"] for e in measured), default=None),
                    elapsed_s=percentiles(rows, "elapsed_s"), queue_s=percentiles(rows, "queue_s"),
                    init_s=percentiles(rows, "init_s"), script_s=percentiles(rows, "script_s"))

    stale = [e for e in finished if e["status"] == "completed" and e.get("name") in invalid]
    explored = [e for e in finished if e["status"] == "explored"]
    failed = sum(e["status"] not in {"completed", "explored"} for e in finished)
    return dict(finished=len(finished), failed=failed, explored=usage(explored),
                failure_share=failed / len(finished) if finished else None,
                statuses=dict(Counter(e["status"] for e in finished)),
                queue_s=percentiles(finished, "queue_s"), elapsed_s=percentiles(finished, "elapsed_s"),
                total=usage(finished + cancelled + obsolete), cancelled=usage(cancelled),
                obsolete=usage(obsolete + stale))


def workflow_metrics(events, completed):
    """Describe the observed work between reviews without assuming its cause."""
    successful = {r.get("turn_id") or r.get("request_id") for r in completed}
    rounds = []
    pending = set()
    for event in events:
        kind = event["event"]
        if kind == "evaluation_start":
            break
        if kind == "review_complete":
            pending.clear()
            rounds.append(dict(round=len(rounds) + 1, at=event.get("at"),
                               issues=len(event.get("issues", [])), resume_requests=0,
                               resumed_members=[], experiments_started=0, invalidations=0))
        elif rounds:
            current = rounds[-1]
            if kind == "reopen_member" or (kind == "opencode_task_start" and event.get("resume")):
                current["resume_requests"] += 1
                pending.add(event.get("task_id") or event["member"])
            elif kind in ("opencode_turn", "inference_start"):
                member = event["member"]
                key = event["turn_id"] if kind == "opencode_turn" else event["request"]
                if (member in pending and key in successful and member not in {"lead", "reviewer", "judge"}
                        and event.get("agent") != "compaction" and event.get("purpose") != "compaction"):
                    pending.discard(member)
                    if member not in current["resumed_members"]:
                        current["resumed_members"].append(member)
            elif kind == "tool_start":
                current["experiments_started"] += 1
            elif kind == "invalidate":
                current["invalidations"] += 1
    return dict(sandbox=sandbox_metrics(events), after_review=rounds)


def collaboration(events, rows):
    """Measure overlapping requests from distinct research sessions."""
    # Associate each request with its own turn. Retried requests in the same
    # session count once, even if their intervals overlap.
    sessions = {}
    for event in events:
        if event["event"] == "opencode_turn" and event["agent"] != "compaction":
            sessions[event["turn_id"]] = (event["session"], event["member"])
        if (event["event"] == "inference_start" and event["member"] not in {"judge", "reviewer"}
                and event.get("purpose") != "compaction"):
            sessions[event["request"]] = (event["member"], event["member"])
    starts_at, ends_at = defaultdict(list), defaultdict(list)
    members = set()
    for r in rows:
        key = r.get("turn_id") or r.get("request_id")
        if key not in sessions or r.get("role") == "compaction":
            continue
        session, member = sessions[key]
        if r.get("session", session) != session or r.get("member", member) != member:
            continue
        members.add(member)
        if r.get("elapsed_s", 0) > 0 and "started_ms" in r:
            start = r["started_ms"]
            starts_at[start].append((session, r))
            ends_at[start + 1000 * r["elapsed_s"]].append(session)
    active, duration_ms, arrivals = Counter(), Counter(), defaultdict(list)
    last = 0
    for now in sorted(starts_at.keys() | ends_at.keys()):
        if active:
            duration_ms[len(active)] += now - last
        # Intervals are half open. Simultaneous arrivals see the same concurrency.
        for session in ends_at.get(now, ()):
            active[session] -= 1
            if not active[session]:
                del active[session]
        batch = starts_at.get(now, ())
        if batch:
            active.update(session for session, _ in batch)
            arrivals[len(active)].extend(row for _, row in batch)
        last = now
    return dict(
        delegates=len(members - {"lead"}),
        peak_sessions=max(duration_ms, default=0),
        overlap_s=round(sum(v for k, v in duration_ms.items() if k > 1) / 1000, 4),
        by_concurrency=[
            dict(sessions=k, seconds=duration_ms[k] / 1000, arrivals=service_metrics(arrivals[k]))
            for k in sorted(duration_ms)
        ],
        **task_metrics(events),
    )


def task_metrics(events):
    """Only a matching end event establishes a task duration."""
    starts, elapsed = defaultdict(deque), []
    native = any(e["event"] == "opencode_turn" for e in events)
    tasks = resumes = 0
    for e in events:
        if e["event"] == "opencode_task_start":
            tasks += 1
            resumes += e["resume"]
            starts[e["session"], e["call"]].append(e)
        elif e["event"] == "spawn_member" and e["member"] != "lead" and not native:
            tasks += 1
        elif e["event"] == "reopen_member":
            resumes += 1
        elif e["event"] == "opencode_task_end":
            pending = starts[e["session"], e["call"]]
            if pending:
                elapsed.append(round(e["at"] - pending.popleft()["at"], 4))
    unclosed = [
        dict(status="missing_end", member=e["member"], session=e["session"], call=e["call"],
             turn_id=e.get("turn_id"), started_s=e["at"], resume=e["resume"], task_id=e.get("task_id"))
        for pending in starts.values() for e in pending
    ]
    return dict(tasks=tasks, resume_requests=resumes, task_elapsed_s=elapsed, unclosed_tasks=unclosed)


def _common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        n += 1
    return n


def topology_metrics(events, lineage=None):
    """Summarize dynamic DAG depth, literature round-trips, and post-review rework type."""
    review_had_issues = False
    first_experiment_at = None
    post_review_exp = False
    post_review_inv = False
    invalidations = 0
    invalidated = set()
    cancellations = 0
    compactions = 0
    published = 0
    lit_after_exp = 0
    # Count one return per research phase, regardless of search pagination.
    awaiting_lookup = set()
    returns = 0
    papers_total = set()
    papers_after_exp = set()
    max_event_depth = 0
    for e in events:
        kind = e["event"]
        if kind == "evaluation_start":
            break
        if e.get("depth") is not None:
            max_event_depth = max(max_event_depth, int(e["depth"]))
        if kind == "publish_artifact":
            published += 1
        elif kind == "tool_start":
            if review_had_issues:
                post_review_exp = True
        elif kind == "tool_end":
            if e.get("status") == "completed":
                awaiting_lookup.add(e["member"])
            if first_experiment_at is None:
                first_experiment_at = e.get("at", 0)
        elif kind == "review_complete":
            awaiting_lookup.add("lead")
            if e.get("issues"):
                review_had_issues = True
        elif kind == "invalidate":
            invalidations += 1
            invalidated.update(e.get("affected") or ())
            if review_had_issues:
                post_review_inv = True
        elif kind == "cancel_member":
            cancellations += 1
        elif (
            kind == "compact"
            or (kind == "opencode_turn" and e.get("agent") == "compaction")
        ):
            compactions += 1
        elif kind == "library":
            if e["member"] in awaiting_lookup:
                returns += 1
                awaiting_lookup.remove(e["member"])
            pid = (e.get("params") or {}).get("paper_id")
            if e.get("action") == "read" and pid:
                papers_total.add(pid)
            if first_experiment_at is not None and e.get("at", -1) > first_experiment_at:
                lit_after_exp += 1
                if e.get("action") == "read" and pid:
                    papers_after_exp.add(pid)
    if not review_had_issues:
        rework = "none"
    elif post_review_inv:
        rework = "upstream_invalidation"
    elif post_review_exp:
        rework = "local_experiment"
    else:
        rework = "text_only"
    dag_nodes = len(lineage) if lineage is not None else published
    max_depth = (
        max((int(node.get("depth", 0)) for node in lineage.values()), default=0)
        if lineage is not None else max_event_depth
    )
    return dict(
        dag_nodes=dag_nodes,
        max_depth=max_depth,
        invalidations=invalidations,
        invalidated_nodes=len(invalidated),
        cancellations=cancellations,
        compactions=compactions,
        literature_round_trips=dict(
            returns=returns,
            calls_after_first_experiment=lit_after_exp,
            papers_total=len(papers_total),
            papers_after_first_experiment=len(papers_after_exp),
        ),
        rework_type=rework,
    )


def reuse_and_sleep_metrics(events, rows):
    """Measure Layer-2 input prefix reuse, selective sleep/resume penalties, and Oracle KV waste."""
    successful = {r.get("turn_id") or r.get("request_id") for r in rows}
    sessions = {}
    resumed_turns = set()
    pending_resume = set()
    for e in events:
        kind = e["event"]
        if kind == "evaluation_start":
            break
        if kind == "reopen_member":
            pending_resume.add(e["member"])
        elif kind == "opencode_task_start" and e.get("resume") and e.get("task_id"):
            pending_resume.add(e["task_id"])
        elif kind == "opencode_turn" and e.get("agent") != "compaction":
            sessions[e["turn_id"]] = (e["session"], e["member"])
            if e["member"] in pending_resume and e["turn_id"] in successful:
                resumed_turns.add(e["turn_id"])
                pending_resume.discard(e["member"])
        elif (
            kind == "inference_start"
            and e["member"] not in {"judge", "reviewer"}
            and e.get("purpose") != "compaction"
        ):
            sessions[e["request"]] = (e["member"], e["member"])
            if e["member"] in pending_resume and e["request"] in successful:
                resumed_turns.add(e["request"])
                pending_resume.discard(e["member"])

    attributed = []
    for r in rows:
        key = r.get("turn_id") or r.get("request_id")
        if key not in sessions or r.get("role") == "compaction":
            continue
        session, member = sessions[key]
        if r.get("session", session) != session or r.get("member", member) != member:
            continue
        attributed.append((key, session, member, r))
    attributed.sort(key=lambda item: item[3].get("started_ms") or 0)

    def seq(r):
        if r.get("block_hashes"):
            return r["block_hashes"]
        if r.get("msg_hashes"):
            return [m.get("sha256") for m in r["msg_hashes"]]
        return None

    last_seq = {}
    other_seqs = defaultdict(list)
    intra_shares, cross_shares = [], []
    system_sessions = defaultdict(set)
    per_session_rows = defaultdict(list)
    for key, session, member, r in attributed:
        per_session_rows[(session, member)].append((key, r))
        if r.get("system_hash"):
            system_sessions[r["system_hash"]].add(session)
        blocks = seq(r)
        if not blocks:
            continue
        if session in last_seq:
            intra_shares.append(_common_prefix_len(blocks, last_seq[session]) / len(blocks))
        best_cross = 0
        for other, seqs in other_seqs.items():
            if other == session:
                continue
            for prev in seqs:
                best_cross = max(best_cross, _common_prefix_len(blocks, prev))
        if any(other != session for other in other_seqs):
            cross_shares.append(best_cross / len(blocks))
        last_seq[session] = blocks
        other_seqs[session].append(blocks)

    resumes = []
    resumed_sessions = set()
    delegated_sessions = set()
    active_token_s = 0.0
    between_turn_token_s = 0.0
    sleeping_resumed_token_s = 0.0
    sleeping_wasted_token_s = 0.0
    end_event = next((e for e in events if e["event"] == "research_end"), None)
    research_end_ms = end_event["time_ns"] / 1e6 if end_event and "time_ns" in end_event else None
    if research_end_ms is None:
        ends = [
            r["started_ms"] + 1000 * r["elapsed_s"]
            for _, _, _, r in attributed
            if r.get("started_ms") is not None and r.get("elapsed_s") is not None
        ]
        research_end_ms = max(ends) if ends else None

    for (session, member), items in per_session_rows.items():
        if member != "lead":
            delegated_sessions.add(session)
        prev_r = None
        for key, r in items:
            usage = r.get("usage") or {}
            pt = usage.get("prompt_tokens")
            elapsed = r.get("elapsed_s")
            if pt is not None and elapsed is not None and elapsed > 0:
                active_token_s += pt * elapsed
            if prev_r is not None:
                prev_end = (
                    prev_r["started_ms"] + 1000 * prev_r["elapsed_s"]
                    if prev_r.get("started_ms") is not None and prev_r.get("elapsed_s") is not None
                    else None
                )
                gap_s = (
                    max(0.0, (r["started_ms"] - prev_end) / 1000.0)
                    if prev_end is not None and r.get("started_ms") is not None
                    else None
                )
                prev_pt = (prev_r.get("usage") or {}).get("prompt_tokens")
                if key in resumed_turns:
                    resumed_sessions.add(session)
                    if gap_s is not None and prev_pt is not None:
                        sleeping_resumed_token_s += prev_pt * gap_s
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                    cur_seq, prev_seq = seq(r), seq(prev_r)
                    expected_share = (
                        _common_prefix_len(cur_seq, prev_seq) / len(cur_seq)
                        if cur_seq and prev_seq else None
                    )
                    actual_share = cached / pt if pt and cached is not None else None
                    evicted = (
                        max(0, round(pt * expected_share) - cached)
                        if pt and cached is not None and expected_share is not None else None
                    )
                    resumes.append(dict(
                        session=session,
                        member=member,
                        sleep_s=round(gap_s, 4) if gap_s is not None else None,
                        prompt_tokens=pt,
                        cached_tokens=cached,
                        expected_reusable_share=round(expected_share, 4) if expected_share is not None else None,
                        actual_cached_share=round(actual_share, 4) if actual_share is not None else None,
                        estimated_evicted_tokens=evicted,
                        ttft_s=r.get("ttft_s"),
                    ))
                elif gap_s is not None and prev_pt is not None:
                    between_turn_token_s += prev_pt * gap_s
            prev_r = r
        if member != "lead" and prev_r is not None and research_end_ms is not None:
            last_end = (
                prev_r["started_ms"] + 1000 * prev_r["elapsed_s"]
                if prev_r.get("started_ms") is not None and prev_r.get("elapsed_s") is not None
                else None
            )
            last_pt = (prev_r.get("usage") or {}).get("prompt_tokens")
            if last_end is not None and last_pt is not None and research_end_ms > last_end:
                sleeping_wasted_token_s += last_pt * (research_end_ms - last_end) / 1000.0

    # Peak distributed working set: sum of latest known prompt_tokens across all started sessions.
    latest_pt = {}
    peak_working_set = 0
    for _, session, _, r in attributed:
        pt = (r.get("usage") or {}).get("prompt_tokens")
        if pt is not None:
            latest_pt[session] = pt
            peak_working_set = max(peak_working_set, sum(latest_pt.values()))

    return dict(
        prefix_reuse=dict(
            measured_intra=len(intra_shares),
            mean_intra_prefix_share=round(sum(intra_shares) / len(intra_shares), 4) if intra_shares else None,
            measured_cross=len(cross_shares),
            mean_cross_prefix_share=round(sum(cross_shares) / len(cross_shares), 4) if cross_shares else None,
            max_shared_system_sessions=max((len(s) for s in system_sessions.values()), default=0),
        ),
        sleep_resume=dict(
            delegated_sessions=len(delegated_sessions),
            resumed_sessions=len(resumed_sessions),
            sleeping_never_resumed=len(delegated_sessions - resumed_sessions),
            events=resumes,
        ),
        working_set=dict(
            peak_total_prompt_tokens=peak_working_set or None,
            active_token_s=round(active_token_s, 2),
            between_turn_token_s=round(between_turn_token_s, 2),
            sleeping_resumed_token_s=round(sleeping_resumed_token_s, 2),
            sleeping_wasted_token_s=round(sleeping_wasted_token_s, 2),
        ),
    )


def analyze(events, rows, *, controlled=False, mechanisms=MECHANISMS, lineage=None):
    labels = phases(events, controlled=controlled, mechanisms=mechanisms)
    groups = defaultdict(list)
    for row in rows:
        groups[classify(row, labels)].append(row)
    completed = [
        r for name, group in groups.items()
        if name not in {"cancelled", "service_error", "incomplete", "unmatched"}
        for r in group
    ]
    total = totals(rows)
    activity = {name: service_metrics(items) for name, items in groups.items()}
    observed = collaboration(events, completed)
    expected = {e["turn_id"] for e in events if e["event"] == "opencode_turn"}
    expected.update(e["request"] for e in events if e["event"] == "inference_start")
    seen = {r.get("turn_id") or r.get("request_id") for r in rows}
    # Classify by the originating dialogue even for cancelled or failed attempts.
    # An online review is part of the commission. Only the post-delivery judge is offline.
    offline_ids = {e["request"] for e in events
                   if e["event"] == "inference_start" and e["member"] == "judge"}
    online, offline, unknown = [], [], []
    for row in rows:
        key = row.get("turn_id") or row.get("request_id")
        if key not in expected:
            unknown.append(row)
        elif key in offline_ids:
            offline.append(row)
        else:
            online.append(row)
    live = service_metrics(online)
    online_groups = defaultdict(list)
    for row in online:
        online_groups[classify(row, labels)].append(row)
    missing = expected - seen
    online_activity = {name: totals(items) for name, items in online_groups.items()}

    def share(stats, breakdown, missing_ids, kinds=("preflight",)):
        if (missing_ids or seen - expected or not stats["prompt_tokens"]
                or stats["prompt_reports"] != stats["attempts"]):
            return None
        numerator = sum(breakdown[k]["prompt_tokens"] for k in kinds if k in breakdown)
        return numerator / stats["prompt_tokens"]

    return dict(
        total=total,
        online=live,
        online_window=online_window(events, online, live, complete=not (missing - offline_ids or unknown)),
        online_by_activity=online_activity,
        offline=service_metrics(offline),
        unattributed=totals(unknown),
        workflow=workflow_metrics(events, completed),
        topology=topology_metrics(events, lineage=lineage),
        reuse=reuse_and_sleep_metrics(events, completed),
        by_activity=activity,
        collaboration=observed,
        missing_turns=len(missing),
        missing_online_turns=len(missing - offline_ids),
        preflight_input_share=share(live, online_activity, missing - offline_ids),
        preflight_plus_response_share=share(live, online_activity, missing - offline_ids,
                                            ("preflight", "response_format")),
        all_preflight_input_share=share(total, activity, missing),
        attempts={r["attempt_id"]: name for name, items in groups.items() for r in items},
    )


def from_trace(run, traces):
    with (run / "events.jsonl").open() as f:
        events = list(map(json.loads, f))
    rows = []
    for path in traces:
        with path.open() as f:
            rows.extend(r for r in map(json.loads, f) if r.get("run") == run.name)
    if not rows:
        raise ValueError("Trace has no requests for this run ID (set OTB_METADATA=1)")
    record = json.loads((run / "summary.json").read_text())
    from scenarios import CASES
    task = CASES.get(record.get("instance"))
    lineage_path = run / "lineage.json"
    lineage = json.loads(lineage_path.read_text()) if lineage_path.exists() else None
    result = analyze(events, rows, controlled=record.get("track") == "controlled",
                     mechanisms=getattr(task, "mechanisms", MECHANISMS), lineage=lineage)
    result["collaboration"].update(contribution_groups(record.get("collaboration", {}).get("contributors", {})))
    save(run / "workload.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("trace", type=Path, nargs="+")
    # Historical analysis commands used --check. Trace read errors still surface.
    parser.add_argument("--check", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        result = from_trace(args.run, args.trace)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({k: v for k, v in result.items() if k != "attempts"}, indent=2))
