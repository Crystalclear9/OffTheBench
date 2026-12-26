"""Replay captured HTTP input and generation budgets on observable dependency edges."""
import asyncio
from collections import defaultdict
from hashlib import sha256
from urllib.parse import quote
import json
import os

from aiohttp import ClientSession, ClientTimeout

from .report import require
from .runner import Verdict, _execute


def compile_episode(folder, events, start):
    """Connect real session turns and explicitly identified child, review and invitation edges."""
    done = {e["request_id"]: e for e in events if e["type"] == "inference.end"}
    rows, streams, turns, tools = {}, defaultdict(list), {}, defaultdict(list)
    unresolved = []
    for e in sorted(events, key=lambda item: item["t_s"]):
        if e["type"] != "inference.request":
            continue
        rid = e["request_id"]
        require(isinstance(rid, str) and rid.isalnum() and rid in done and rid not in rows,
                "duplicate request or missing request end")
        require(e["protocol"] in ("chat/completions", "responses"), "unknown replay route")
        path = folder / "requests" / (rid + ".json")
        require(path.is_file() and path.resolve().is_relative_to(folder.resolve()),
                f"missing captured input for {rid}")
        data = path.read_bytes()
        require(sha256(data).hexdigest() == e["body_sha256"], "captured input changed")
        native = e.get("native", {})
        session = native.get("session") or native.get("member") or e["member"]
        row = rows[rid] = dict(id=rid, member=e["member"], stream=session, protocol=e["protocol"],
                              native={k: v for k,v in native.items() if k in
                                      ("session","role","depth","turn","run","member") and isinstance(v,str)},
                              start=e["t_s"], end=done[rid]["t_s"], path=str(path),
                              sha=e["body_sha256"], parents=set(), source_outcome=done[rid]["outcome"],
                              prompt=done[rid].get("prompt_tokens"), output=done[rid].get("completion_tokens"))
        if native.get("turn"):
            turn = native["turn"]
            turns[turn] = rid if turn not in turns else None
        for call in done[rid].get("tool_call_ids", []):
            tools[call].append(rid)
        prior = [x for x in streams[session] if rows[x]["end"] <= row["start"]]
        if prior:
            row["parents"].add(prior[-1])
        streams[session].append(rid)
    require(bool(rows), "zero captured online requests")

    markers = {(e["request_id"], e["call"]): e for e in events if e["type"] == "inference.tool_ready"}

    order = {rid: i for i, rid in enumerate(rows)}

    def edge(a, b, reason, call=None):
        if not a or not b or order[a] >= order[b]:
            unresolved.append(reason)
        elif rows[a]["end"] <= rows[b]["start"]:
            rows[b]["parents"].add(a)
        elif (a, call) in markers and b and a != b and rows[a]["start"] < rows[b]["start"]:
            mark = markers[a, call]
            if mark["t_s"] <= rows[b]["start"]:
                rows[b].setdefault("stream_edges", []).append({
                    "source": a, "tool": mark["tool"], "ordinal": mark["ordinal"], "t_s": mark["t_s"]})
            else:
                unresolved.append(reason)
        else:
            unresolved.append(reason)

    actions = {e.get("action_id"): e.get("call") for e in events if e["type"] == "client.tool"
               and e.get("action_id") is not None}
    # Some providers reuse a tool ID on a later turn or in a second session.
    # Pair each return with its own start, falling back to a single legacy match.
    pending = defaultdict(list)
    for e in sorted(events, key=lambda row: row["t_s"]):
        if e["type"] == "delegate.start":
            pending[e.get("call")].append(e)
        if e["type"] == "request.dependency":
            edge(turns.get(e.get("before")), turns.get(e.get("after")), "adapter", e.get("call"))
        if e["type"] == "team.invite":
            call = actions.get(e["action_id"])
            parents = [x for x in tools.get(call, []) if rows[x]["start"] <= e["t_s"]
                       and (not e.get("player") or rows[x]["member"] == e["player"])]
            children = [x for x, row in rows.items()
                        if row["member"] == e["member"] and row["start"] >= e["t_s"]]
            edge(parents[0] if len(parents) == 1 else None, children[0] if children else None,
                 "invitation", call)
        if e["type"] == "delegate.end":
            candidates = pending[e.get("call")]
            matches = [x for x in candidates if x.get("turn_id") == e.get("turn_id")]
            if not matches and len(candidates) == 1 and not candidates[0].get("turn_id"):
                matches = candidates[:]
            parent = turns.get(e.get("turn_id"))
            if not e.get("call") or len(matches) != 1 or not parent:
                unresolved.append("delegate")
                continue
            origin = matches[0]
            candidates.remove(origin)
            children = [x for x in streams.get(e.get("task_id"), [])
                        if origin["t_s"] <= rows[x]["start"] and rows[x]["end"] <= e["t_s"]]
            if not children:
                unresolved.append("child session")
                continue
            edge(parent, children[0], "dispatch", e.get("call"))
            after = next((x for x in streams[rows[parent]["stream"]] if rows[x]["start"] >= e["t_s"]), None)
            if after:
                edge(children[-1], after, "return")
        if e["type"] == "client.tool" and e.get("method") == "review":
            parent = turns.get(e.get("turn_id"))
            if not parent:
                unresolved.append("review source")
                continue
            after = next((x for x in streams[rows[parent]["stream"]] if rows[x]["start"] > e["t_s"]), None)
            review = [x for x in streams.get("reviewer", []) if rows[x]["start"] >= e["t_s"]
                      and (not after or rows[x]["end"] <= rows[after]["start"])]
            if review:
                edge(parent, review[0], "review start", e.get("call"))
                if after:
                    edge(review[-1], after, "review join")
    unresolved.extend("open delegation" for calls in pending.values() for _ in calls)
    for row in rows.values():
        row["parents"] = sorted(row["parents"])
        anchors = [start] + [rows[p]["end"] for p in row["parents"]]
        anchors += [mark["t_s"] for mark in row.get("stream_edges", [])]
        row["gap"] = max(0.0, row["start"] - max(anchors))
    return rows, unresolved


def coverage(source, replayed):
    """Independently account for fixed inputs, without inferring missing work from elapsed time."""
    def files(folder):
        plan = json.loads((folder / "plan.json").read_text(encoding="utf8"))
        events = [json.loads(x) for x in (folder / "events.jsonl").read_text(encoding="utf8").splitlines()]
        return plan, events

    src, live = files(source)
    dst, fixed = files(replayed)
    require(src["mode"] == "online" and src.get("capture") and dst["mode"] == "replay"
            and dst["source_run"] == src["run_id"] and src["episodes"] == dst["episodes"]
            and src["model"] == dst["model"], "wrong online batch for this replay")
    index = {s["episode_id"]: i for i, s in enumerate(src["episodes"])}
    submitted, finished = set(), set()
    results = {}
    for row in src["episodes"]:
        results.setdefault(row["scenario"], dict(expected=0, sent=0, same_body=0, successful=0,
                                                 missing=0, unresolved_edges=0))
        results[row["scenario"]]["unresolved_edges"] += len(dst["unresolved_edges"].get(row["episode_id"], []))
    expected = {}
    for e in live:
        if e["type"] != "inference.request":
            continue
        k, rid = e["episode_id"], e["request_id"]
        require(rid.isalnum() and (k,rid) not in expected, "invalid captured request")
        base = source / "episodes" / f"{index[k]:05d}"
        file = base / "requests" / (rid + ".json")
        require(file.is_file() and file.resolve().is_relative_to(base.resolve()) and
                sha256(file.read_bytes()).hexdigest() == e["body_sha256"], "capture changed")
        expected[k,rid] = e
        results[e["scenario"]]["expected"] += 1
    for e in fixed:
        if e["type"] not in ("inference.request", "inference.end"):
            continue
        ref = e["episode_id"], e.get("source_id")
        require(ref in expected, "unknown replay source")
        row = expected[ref]
        stats = results[row["scenario"]]
        require(e["member"] == row["member"] and e["scenario"] == row["scenario"], "wrong replay owner")
        if e["type"] == "inference.request":
            require(ref not in submitted and e["body_sha256"] == row["body_sha256"]
                    and e["protocol"] == row["protocol"], "duplicate or altered replay input")
            submitted.add(ref)
            stats["sent"] += 1
            stats["same_body"] += 1
        else:
            require(ref in submitted and ref not in finished, "missing or duplicate replay start")
            finished.add(ref)
            stats["successful"] += int(e["outcome"] == "ok")
    require(finished == submitted, "missing replay outcomes")
    for stats in results.values():
        stats["missing"] = stats["expected"] - stats["sent"]
    return results


async def replay(source, output, upstream, service_id, run_id):
    from pathlib import Path
    plan = json.loads((source / "plan.json").read_text(encoding="utf8"))
    require(plan["mode"] == "online" and plan.get("capture") and plan.get("profile") != "check",
            "a captured online model run is required")
    require(upstream and run_id != plan["run_id"], "new run ID and endpoint required")
    grouped, jobs = defaultdict(list), {}
    for line in (source / "events.jsonl").read_text(encoding="utf8").splitlines():
        e = json.loads(line)
        grouped[e["episode_id"]].append(e)
    for i, slot in enumerate(plan["episodes"]):
        k = slot["episode_id"]
        jobs[k] = compile_episode(source / "episodes" / f"{i:05d}", grouped[k], slot["at_s"])
    plan.update(mode="replay", source_run=plan["run_id"], run_id=run_id, service_id=service_id,
                capture=False, request_defaults={}, replay_scope="observed_sessions_and_explicit_edges")
    plan["replay_expected"] = {k: len(rows) for k, (rows, _) in jobs.items()}
    plan["unresolved_edges"] = {k: unresolved for k, (_, unresolved) in jobs.items() if unresolved}

    async def run_one(_, ctx):
        nodes, unresolved = jobs[ctx.episode_id]
        ctx.fixed_work = nodes
        completed = {ref: asyncio.Event() for ref in nodes}
        gates = {(mark["source"], mark["ordinal"], mark["tool"]): asyncio.Event()
                 for row in nodes.values() for mark in row.get("stream_edges", [])}
        missing = []

        def release_delta(source_id, ordinal, tool):
            gate = gates.get((source_id, ordinal, tool))
            if gate:
                gate.set()
        ctx.on_tool_delta = release_delta
        # Use the gateway verdict, including protocol errors returned with HTTP 200.
        ok = ctx.replay_successes
        receipt = ctx.workdir / "replay.json"
        public = [{k: v for k, v in row.items() if k != "path"} for row in nodes.values()]
        async with ClientSession(timeout=ClientTimeout(total=None)) as http:
            async def send(row):
                for parent in row["parents"]:
                    await completed[parent].wait()
                for mark in row.get("stream_edges", []):
                    await gates[mark["source"], mark["ordinal"], mark["tool"]].wait()
                if row["parents"] or row.get("stream_edges"):
                    await asyncio.sleep(row["gap"])
                else:
                    from time import perf_counter
                    await asyncio.sleep(max(0, ctx.planned_at + row["gap"] - perf_counter()))
                raw = Path(row["path"]).read_bytes()
                require(sha256(raw).hexdigest() == row["sha"], "input changed during replay")
                url = ctx.base_url(row["member"]) + "/" + row["protocol"]
                ctx.emit("replay.sent", source_id=row["id"], parent_ids=row["parents"], gap_s=row["gap"])
                headers = {"Content-Type": "application/json", "X-OTB-Replay-Source": row["id"]}
                if plan.get("forward_metadata"):
                    for key, val in row["native"].items():
                        headers["X-OTB-" + key.title()] = quote(val, safe="-._~")
                try:
                    async with http.post(url, data=raw, headers=headers) as resp:
                        async for _chunk in resp.content.iter_any():
                            pass
                finally:
                    for (ref, index, name), gate in gates.items():
                        if ref == row["id"] and not gate.is_set():
                            missing.append([ref, index])
                            ctx.emit("replay.missing_tool_delta", source_id=ref, ordinal=index)
                            gate.set()
                    completed[row["id"]].set()
            async with asyncio.TaskGroup() as tasks:
                for row in nodes.values():
                    tasks.create_task(send(row))
        receipt.write_text(json.dumps(dict(nodes=public, succeeded=sorted(ok), unresolved_edges=unresolved,
                                           missing_tool_deltas=missing)),
                           encoding="utf8")
        if len(ok) != len(nodes):
            return Verdict("error", receipt.name, reason="incomplete HTTP replay")
        if missing or unresolved:
            return Verdict("unverified", receipt.name, reason="partial dependency coverage")
        return Verdict("replayed", receipt.name)

    return await _execute(plan, {s["scenario"]: run_one for s in plan["episodes"]}, output,
                          upstream=upstream, api_key=os.getenv("OTB_ENGINE_KEY"))
