"""Re-run the native engine and compare every recorded state. Never contacts an external LLM."""

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from runtime.cases import judge
from runtime.games import GAMES
from runtime.gateway import PAID, replay
from runtime.tasks import Task


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def normalized(x):
    return json.loads(json.dumps(x, default=lambda v: v.item()))


def check(folder, do_replay=False):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    cfg = read("config.json")
    task = Task(**cfg["task"])
    result = read("verdict.json")
    events = [json.loads(s) for s in (folder / "events.jsonl").read_text(encoding="utf8").splitlines()]
    require(result["case_id"] == task.task_id and result["mode"] == cfg["mode"], "identity")
    for i, e in enumerate(events, 1):
        require(
            e["event_id"] == i and e["run_id"] == result["run_id"] and e["case_id"] == task.task_id,
            "mixed trace",
        )
    require(events[-1]["type"] == "world.closed", "missing closure")
    if result["status"] in ("timeout", "error"):
        return result
    calls = {e["event_id"]: e for e in events if e["type"] == "game.submit"}
    replies = {e["action_id"]: e for e in events if e["type"] == "game.receipt"}
    require(calls.keys() == replies.keys(), "missing tool receipt")
    links = set()
    sessions = {}
    reqs = {e["event_id"] for e in events if e["type"] == "inference.request"}
    require(
        reqs == {e["request_id"] for e in events if e["type"] == "inference.end"}, "unfinished requests"
    )
    for e in events:
        if e["type"] == "cli.tool_use":
            p = e["player"]
            require(
                sessions.setdefault(p, e["session_id"]) == e["session_id"] and e["session_id"],
                "CLI identity",
            )
            k = e["action_id"]
            if k is not None:
                require(
                    k not in links and p == calls[k]["player"] and e["tool"] == "game_" + calls[k]["op"],
                    "tool link",
                )
                links.add(k)
    if cfg["mode"] == "fixture":
        require(
            len(set(sessions.values())) == task.participants and links == calls.keys() and reqs,
            "missing fixture coverage",
        )
    if cfg["mode"] == "paid":
        versions = [e for e in events if e["type"] == "inference.version"]
        require(
            len(versions) == 1
            and versions[0]["badge"] == "1214"
            and versions[0]["name"] == "DeepSeek-V4.1-Flash",
            "wrong or missing provider version",
        )
        provider = {
            e["request_id"] for e in events if e["type"] == "inference.provider" and e["model"] == PAID
        }
        answered = {e["player"] for e in events if e["event_id"] in provider}
        require(
            bool(sessions) and set(sessions) <= answered and provider <= reqs,
            "missing provider response",
        )
        require(
            all(e["model"] == PAID for e in events if e["type"] == "inference.request"),
            "wrong request model",
        )
    game = GAMES[task.environment](task)
    owners = list(task.initial_state.get("owners", [f"P{i}" for i in range(task.participants)]))
    changes = 0
    offers = {}
    try:
        game.open()
        require(
            normalized(game.snapshot())
            == next(e["state"] for e in events if e["type"] == "world.ready"),
            "initial state",
        )
        for e in events:
            if (
                e["type"] == "game.submit"
                and e["op"] == "offer"
                and replies[e["event_id"]]["result"]["ok"]
            ):
                seat = e["args"]["seat"]
                require(e["player"] == owners[seat], "invalid offering player")
                offers[seat] = e["args"]["to"]
            if e["type"] == "team.transfer":
                require(
                    offers.pop(e["seat"], None) == e["player"] == calls[e["action_id"]]["player"],
                    "missing offer",
                )
                require(
                    owners[e["seat"]] == e["previous"] and calls[e["action_id"]]["op"] == "accept",
                    "bad handoff",
                )
                owners[e["seat"]] = e["player"]
                changes += 1
            if e["type"] != "world.step":
                continue
            require(
                not game.done and len(e["actions"]) == len(e["action_ids"]) == len(owners),
                "invalid frame",
            )
            for i, k in enumerate(e["action_ids"]):
                if cfg["mode"] == "control":
                    continue
                if k is None:
                    require(e["actions"][i] == ".", "unattributed input")
                    continue
                a = calls[k]
                moves = replies[k]["result"].get("moves", a["args"]["moves"])
                j = e["tick"] - a["tick"] - 1
                require(
                    k in links
                    and a["op"] == "play"
                    and a["player"] == owners[i]
                    and a["args"]["seat"] == i
                    and 0 <= j < len(moves)
                    and moves[j] == e["actions"][i],
                    "input differs from CLI submission",
                )
            game.step(e["actions"])
            if e.get("native") is not None:
                require(game.native == e["native"], "native control mismatch")
            require(
                game.tick == e["tick"]
                and normalized(game.snapshot()) == e["state"]
                and game.done == e["done"],
                f"native mismatch at step {game.tick}",
            )
        require(
            game.done
            and game.tick == result["tick"]
            and normalized(game.snapshot()) == read("evidence.json"),
            "terminal state",
        )
        ok, score = judge(task, game.snapshot(), game.tick)
        require(
            result["status"] == ("success" if ok else "incomplete") and result["score"] == score,
            "bad verdict",
        )
    finally:
        game.close()
    report = dict(
        result,
        verified_steps=game.tick,
        cli_sessions=len(sessions),
        requests=len(reqs),
        linked_tools=len(links),
        transfers=changes,
        peak_sampled_rss=max((e["rss"] for e in events if e["type"] == "system.sample"), default=None),
        max_clock_lag=max(e["lag"] for e in events if e["type"] == "world.step"),
        arrival_delay=events[0]["time"],
        verified_at=next(e["time"] for e in events if e["type"] == "evaluation.finished"),
    )
    if do_replay and cfg["mode"] == "fixture":
        report["http_replayed"] = asyncio.run(replay(folder, task, events))
    return report


def analyze(batch, do_replay):
    plan = json.loads((batch / "plan.json").read_text(encoding="utf8"))
    reports = [check(batch / f"{i:02}-{key}", do_replay) for i, (_, key) in enumerate(plan)]
    return {
        "submitted": len(plan),
        "statuses": dict(Counter(r["status"] for r in reports)),
        "totals": {
            key: sum(r.get(key, 0) for r in reports)
            for key in (
                "cli_sessions",
                "requests",
                "linked_tools",
                "transfers",
                "verified_steps",
                "http_replayed",
            )
        },
        "runs": reports,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", type=Path)
    ap.add_argument("--replay-http", action="store_true", help="fixture only, local endpoint")
    args = ap.parse_args()
    report = analyze(args.batch, args.replay_http)
    (args.batch / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(report["statuses"], report["totals"])
