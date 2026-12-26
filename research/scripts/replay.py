"""Dual-track Fixed-Work Replay (All-Work / Successful-Work) with L1/L2 consistency reporting.

Replays recorded OpenCode or live MAS runs against an OpenAI-compatible serving endpoint
from `events.jsonl` and sanitized request bodies recorded via `OTB_RECORD_BODIES`.
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

from runtime.adapter import ChatCompletions
from runtime.sandbox import DEFAULT_MEMORY_GIB, DEFAULT_THREADS, Pool
from runtime.workload import percentiles


def open_jsonl(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else path.open("r")


def load_bodies(paths):
    by_run = defaultdict(list)
    for path in paths:
        with open_jsonl(path) as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("run") and row.get("messages"):
                    by_run[row["run"]].append(row)
    for rows in by_run.values():
        rows.sort(key=lambda r: r.get("started_ms") or 0)
    return by_run


def select_runs(run_dirs, track):
    selected = []
    for run in sorted(run_dirs):
        summary_path = run / "summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text())
        if track == "success" and summary.get("status") != "accepted":
            continue
        selected.append((run, summary))
    return selected


def body_prefix_hash(row):
    payload = json.dumps(
        {"tools": row.get("tools"), "messages": row.get("messages")},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


async def replay_tool(run_dir, event, pool, mode, data_path):
    if mode == "sleep":
        elapsed = event.get("elapsed_s") or 0
        if elapsed > 0:
            await asyncio.sleep(elapsed)
        return dict(mode="sleep", elapsed_s=elapsed)
    rid = event.get("receipt")
    if not rid or not (run_dir / rid / "experiment.py").is_file() or data_path is None:
        elapsed = event.get("elapsed_s") or 0
        if elapsed > 0:
            await asyncio.sleep(elapsed)
        return dict(mode="sleep_fallback", elapsed_s=elapsed)
    script = (run_dir / rid / "experiment.py").read_text()
    receipt = json.loads((run_dir / rid / "receipt.json").read_text())
    inputs = {}
    files = {}
    lineage_path = run_dir / "lineage.json"
    if lineage_path.is_file():
        lineage = json.loads(lineage_path.read_text())
        for name in receipt.get("input_artifact_ids", ()):
            node = lineage.get(name)
            if not node:
                continue
            inputs[name] = node["content"]
            in_rid = node.get("receipt_id")
            if in_rid and (run_dir / in_rid / "receipt.json").is_file():
                meta = json.loads((run_dir / in_rid / "receipt.json").read_text()).get("export")
                if meta:
                    art = run_dir / in_rid / ("artifact." + meta["format"])
                    if meta["format"] == "files" and art.is_dir():
                        files[name] = {k: (art / k).read_bytes() for k in meta["files"]}
                    elif art.is_file():
                        files[name] = art.read_bytes()
    result = await pool.run(script, data_path, inputs, files)
    return dict(mode="exec", status=result["status"], elapsed_s=result["elapsed_s"], queue_s=result.get("queue_s"))


async def send_recorded(service, row, *, ignore_eos=True):
    usage_orig = row.get("usage") or {}
    target_tokens = usage_orig.get("completion_tokens")
    body = dict(
        service.generation | row.get("generation", {}),
        model=service.model,
        messages=row["messages"],
        stream=True,
        stream_options={"include_usage": True},
    )
    if row.get("tools"):
        body["tools"] = row["tools"]
    if row.get("response_format"):
        body["response_format"] = row["response_format"]
    if isinstance(target_tokens, int) and target_tokens > 0:
        body.pop("max_completion_tokens", None)
        body["max_tokens"] = target_tokens
        if ignore_eos:
            body["ignore_eos"] = True
    headers = {
        f"X-OTB-{name}": quote(str(row[key]), safe="")
        for name, key in (("Run", "run"), ("Session", "session"), ("Member", "member"),
                          ("Role", "role"), ("Depth", "depth"), ("Turn", "turn_id"))
        if row.get(key) is not None
    }
    if row.get("request_id"):
        headers["X-Request-Id"] = row["request_id"]
    started = time.monotonic()
    first = last = None
    usage = {}
    status = None
    error = None
    try:
        async with service.client.stream("POST", "chat/completions", json=body, headers=headers) as response:
            status = response.status_code
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                part = json.loads(payload)
                if part.get("usage"):
                    usage.update(part["usage"])
                for item in part.get("choices") or []:
                    delta = item.get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning") or delta.get("tool_calls"):
                        last = time.monotonic()
                        if first is None:
                            first = last
    except Exception as exc:
        error = repr(exc)
    elapsed = time.monotonic() - started
    out = dict(
        attempt_id=row["attempt_id"],
        run=row["run"],
        session=row.get("session") or row.get("member") or "lead",
        status=status,
        error=error,
        elapsed_s=elapsed,
        ttft_s=(first - started) if first is not None else None,
        tpot_s=((last - first) / (usage["completion_tokens"] - 1))
        if first is not None and (usage.get("completion_tokens") or 0) > 1
        else None,
        orig_prompt_tokens=usage_orig.get("prompt_tokens"),
        orig_completion_tokens=target_tokens,
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        cached_tokens=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        prefix_hash=body_prefix_hash(row),
    )
    out["l1_length_match"] = (
        out["completion_tokens"] == target_tokens
        if target_tokens is not None and out["completion_tokens"] is not None
        else None
    )
    out["l2_prompt_match"] = (
        out["prompt_tokens"] == out["orig_prompt_tokens"]
        if out["orig_prompt_tokens"] is not None and out["prompt_tokens"] is not None
        else None
    )
    return out


def turn_dependencies(events):
    """Link only explicit dispatches and joins. Sibling tasks remain independent."""
    last, pending, parents = {}, defaultdict(set), {}
    # A new OpenCode session ID becomes known only on task return.
    children = {e["call"]: e["task_id"] for e in events
                if e["event"] == "opencode_task_end" and e.get("task_id") and e.get("call")}
    for event in events:
        kind = event["event"]
        if kind == "evaluation_start":
            break
        member = event.get("member")
        if kind in ("opencode_task_start", "spawn_member", "reopen_member"):
            child = member
            if kind == "opencode_task_start":
                child = event.get("task_id") or children.get(event.get("call"))
            if child and child != "lead" and "lead" in last:
                pending[child].add(last["lead"])
        elif kind in ("opencode_task_end", "wait_any", "review_complete"):
            if kind == "review_complete":
                ready = ["reviewer"]
            elif kind == "wait_any":
                ready = event["ready"]
            else:
                ready = [event.get("task_id")]
            pending["lead"].update(last[name] for name in ready if name in last)
        elif kind in ("opencode_turn", "inference_start"):
            turn = event["request"] if kind == "inference_start" else event["turn_id"]
            if member == "reviewer" and "lead" in last:
                pending[member].add(last["lead"])
            if member in pending:
                parents[turn] = pending.pop(member)
            last[member] = turn
    return parents


async def replay_run(run_dir, summary, rows, service, pool, *, tools_mode="sleep",
                     ignore_eos=True, arrival_offset=0.0):
    if arrival_offset > 0:
        await asyncio.sleep(arrival_offset)
    started = time.monotonic()
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    # Only replay online turns (exclude post-delivery offline judge traffic).
    offline_ids = {
        e["request"] for e in events
        if e["event"] == "inference_start" and e["member"] == "judge"
    }
    online_rows = [
        r for r in rows
        if (r.get("turn_id") or r.get("request_id")) not in offline_ids
    ]
    if not online_rows:
        return dict(run=run_dir.name, instance=summary.get("instance"), requests=[], tools=[], elapsed_s=0.0)

    data_path = None
    if tools_mode == "exec":
        from queries import CASES
        task = CASES.get(summary.get("instance"))
        if task:
            data_path = task.full_data if summary.get("data_scale") == "full" else task.data

    # A retry belongs to the same turn. Joins must wait for the final attempt.
    t0_ms = min(r["started_ms"] for r in online_rows if r.get("started_ms") is not None)
    by_session = defaultdict(list)
    dependencies = turn_dependencies(events)
    last_attempt = {}
    done = {}
    for r in sorted(online_rows, key=lambda r: r["started_ms"]):
        last_attempt[r.get("turn_id") or r.get("request_id")] = r
        done[r["attempt_id"]] = asyncio.Event()
        by_session[r.get("session") or r.get("member") or "lead"].append(r)

    # Map OpenCode session IDs to logical member names so tool events align for lead and delegates.
    session_to_member = {}
    for e in events:
        if e["event"] == "opencode_turn" and e.get("session") and e.get("member"):
            session_to_member[e["session"]] = e["member"]

    tools_by_member = defaultdict(list)
    for e in events:
        if e["event"] == "evaluation_start":
            break
        if e["event"] in ("tool_end", "tool_cancelled", "tool_obsolete"):
            tools_by_member[e.get("member", "lead")].append(e)

    results = []
    tool_results = []

    def end_ms(row):
        return row["started_ms"] + 1000 * (row.get("elapsed_s") or 0)

    async def drive_session(session, items):
        member = session_to_member.get(session) or items[0].get("member") or session
        tools = iter(tools_by_member[member])
        tool = next(tools, None)
        previous_end = t0_ms
        for idx, row in enumerate(items):
            # Remove recorded wait time when the corresponding work is replayed.
            # Without a recorded parent request, preserve the original local gap.
            turn = row.get("turn_id") or row.get("request_id")
            for parent in dependencies.get(turn, ()):
                source = last_attempt.get(parent)
                if source and source["started_ms"] < row["started_ms"]:
                    await done[source["attempt_id"]].wait()
                    previous_end = max(previous_end, end_ms(source))
            gap = (row["started_ms"] - previous_end) / 1000
            if gap > 0:
                await asyncio.sleep(gap)
            results.append(await send_recorded(service, row, ignore_eos=ignore_eos))
            previous_end = end_ms(row)
            boundary = items[idx + 1]["started_ms"] if idx + 1 < len(items) else float("inf")
            while tool and tool.get("time_ns", 0) / 1e6 <= boundary:
                result = await replay_tool(run_dir, tool, pool, tools_mode, data_path)
                tool_results.append(dict(result, event=tool["event"], member=member))
                previous_end += 1000 * (tool.get("elapsed_s") or 0)
                tool = next(tools, None)
            done[row["attempt_id"]].set()

    async with asyncio.TaskGroup() as group:
        for session, items in by_session.items():
            group.create_task(drive_session(session, items))
    return dict(
        run=run_dir.name,
        instance=summary.get("instance"),
        orig_status=summary.get("status"),
        elapsed_s=round(time.monotonic() - started, 4),
        requests=results,
        tools=tool_results,
    )


async def run_replay(args):
    run_dirs = [p for p in args.runs if p.is_dir()]
    if len(run_dirs) == 1 and not (run_dirs[0] / "summary.json").is_file():
        run_dirs = [p for p in sorted(run_dirs[0].iterdir()) if p.is_dir() and (p / "summary.json").is_file()]
    selected = select_runs(run_dirs, args.track)
    bodies = load_bodies(args.bodies)
    service = ChatCompletions(
        args.base_url or os.environ["OTB_BASE_URL"],
        args.model or os.environ["OTB_MODEL"],
        os.getenv("OTB_API_KEY"),
        stream=True,
        structured=False,
        generation=json.loads(os.getenv("OTB_GENERATION", "{}")),
        timeout=float(os.getenv("OTB_HTTP_TIMEOUT", "300")),
    )
    pool = Pool(args.slots, threads=args.cpu_threads, memory_gib=args.memory_gib)
    try:
        offsets = []
        for idx, (_, summary) in enumerate(selected):
            if args.arrival_interval is not None:
                offsets.append(idx * args.arrival_interval)
            else:
                offsets.append(float((summary.get("arrival") or {}).get("planned_s", 0.0)))
        runs = await asyncio.gather(*(
            replay_run(
                run_dir, summary, bodies.get(run_dir.name, []), service, pool,
                tools_mode=args.tools, ignore_eos=not args.no_ignore_eos, arrival_offset=offset,
            )
            for (run_dir, summary), offset in zip(selected, offsets, strict=True)
        ))
    finally:
        await service.client.aclose()

    all_reqs = [r for run in runs for r in run["requests"]]
    ok = [r for r in all_reqs if r["status"] == 200 and not r["error"]]
    prompts = [r["prompt_tokens"] for r in ok if r["prompt_tokens"] is not None]
    cached = [r["cached_tokens"] for r in ok if r["cached_tokens"] is not None]
    l1 = [r["l1_length_match"] for r in ok if r["l1_length_match"] is not None]
    l2 = [r["l2_prompt_match"] for r in ok if r["l2_prompt_match"] is not None]
    consistency = ["L1" if l1 and all(l1) else "L1_partial", "L2" if l2 and all(l2) else "L2_input_replayed"]
    report = dict(
        track=args.track,
        tools_mode=args.tools,
        consistency=consistency,
        runs_replayed=len(runs),
        requests=len(all_reqs),
        succeeded=len(ok),
        ttft_s=percentiles(ok, "ttft_s"),
        tpot_s=percentiles(ok, "tpot_s"),
        elapsed_s=percentiles(ok, "elapsed_s"),
        prompt_tokens=sum(prompts) if prompts else None,
        cached_tokens=sum(cached) if cached else None,
        cached_input_share=(sum(cached) / sum(prompts)) if prompts and len(cached) == len(prompts) else None,
        l1_exact_rate=(sum(l1) / len(l1)) if l1 else None,
        l2_exact_rate=(sum(l2) / len(l2)) if l2 else None,
        runs=runs,
    )
    if args.output:
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}, indent=2, ensure_ascii=False))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True,
                        help="Run directory (or parent runs/ folder) to replay")
    parser.add_argument("--bodies", type=Path, nargs="+", required=True,
                        help="Recorded request bodies file(s) from OTB_RECORD_BODIES")
    parser.add_argument("--track", choices=("all", "success"), default="all")
    parser.add_argument("--tools", choices=("sleep", "exec"), default="sleep")
    parser.add_argument("--base-url")
    parser.add_argument("--model")
    parser.add_argument("--arrival-interval", type=float,
                        help="Override per-run arrival interval in seconds")
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--cpu-threads", type=int, default=DEFAULT_THREADS)
    parser.add_argument("--memory-gib", type=int, default=DEFAULT_MEMORY_GIB)
    parser.add_argument("--no-ignore-eos", action="store_true")
    parser.add_argument("--output", type=Path)
    asyncio.run(run_replay(parser.parse_args()))


if __name__ == "__main__":
    main()
