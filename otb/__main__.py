"""Run a batch, check its ledger or replay captured inference work."""
import argparse
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from .report import check_batch, require
from .runner import run_batch
from .scenes import Scenes, catalogue, RESEARCH, extensions, check_receipt, default_research_python, adapter_cases, research_packs
from .analysis import capacity, diagnose, expand


def load(folder, name):
    return [json.loads(s) for s in (folder / name).read_text(encoding="utf8").splitlines()]


def check(folder, adapters=None):
    if adapters is None:
        adapters = extensions()
    plan = json.loads((folder / "plan.json").read_text(encoding="utf8"))
    records = load(folder, "verdicts.jsonl")
    events = load(folder, "events.jsonl")
    report = check_batch(plan, events, records)
    ids = {slot["episode_id"]: i for i, slot in enumerate(plan["episodes"])}
    deliveries = {(e["episode_id"], e["delivery_id"]): e for e in events if e["type"] == "delivery.available"}
    for row in records:
        if row["status"] not in ("accepted", "replayed"):
            continue
        evidence = Path(row["evidence_ref"])
        require(not evidence.is_absolute() and ".." not in evidence.parts, "invalid evidence path")
        path = (folder / evidence).resolve()
        own = (folder / "episodes" / f"{ids[row['episode_id']]:05d}").resolve()
        require(path.is_relative_to(own) and own.is_relative_to(folder.resolve())
                and path.is_file() and path.stat().st_size, "missing or displaced evidence")
        if row.get("evidence_sha256"):
            require(sha256(path.read_bytes()).hexdigest() == row["evidence_sha256"], "changed evidence")
        if row["status"] == "accepted":
            marker = deliveries.get((row["episode_id"], row["delivery_id"]))
            require(marker and marker.get("available_s", row["available_s"]) == row["available_s"]
                    and row["available_s"] <= marker["t_s"] <= row["terminal_s"], "missing or changed delivery")
            check_receipt(path, row, plan["episodes"][ids[row["episode_id"]]], adapters)
    saved = json.loads((folder / "report.json").read_text(encoding="utf8"))
    if "replay" not in saved and plan["mode"] == "online":
        saved["replay"] = None
    if report != saved and "report_version" not in plan:
        legacy = check_batch(plan, events, records, legacy_tool_times=True)
        require(legacy == saved, "report does not match ledger")
        report["recomputed_fields"] = ["tool_total_p95_s"]
    else:
        require(report == saved, "report does not match ledger")
    return report


def details(path, adapters=None):
    plan = json.loads((path / "plan.json").read_text(encoding="utf8"))
    report = check(path, adapters)
    analysis = diagnose(plan, load(path, "events.jsonl"), load(path, "verdicts.jsonl"))
    return plan, report, analysis


async def run(plan, output, url, adapters=None):
    output = output.resolve()
    require(not output.exists(), "choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    test = plan.get("profile") == "check"
    if test:
        url = "http://127.0.0.1:1/v1"
    require(url, "supply --upstream or OTB_UPSTREAM")
    log = output.parent / (output.name + ".research.log")
    async with Scenes(plan, os.getenv("OTB_RESEARCH_PYTHON"), os.getenv("OTB_GAMING_PYTHON"), adapters) as scenes:
        registry = await scenes.prepare(log)
        await run_batch(plan, registry, output, upstream=url, api_key=os.getenv("OTB_ENGINE_KEY"))
    if log.is_file():
        log.replace(output / "research.log")
    _, summary, diagnostic = details(output, adapters)
    (output / "analysis.json").write_text(json.dumps(diagnostic, indent=2) + "\n", encoding="utf8")
    return summary


def main():
    parser = argparse.ArgumentParser(epilog=(
        "Add a trusted scene with --adapter MODULE (SCENARIO, cases, validate, async run_one, verify). "
        "OTB_RESEARCH_PACKS selects JSONL commissions with id, question, data (relative CSV). "
        "OTB_GAMING_PACKS selects additional game JSONL files. Separate packs with os.pathsep."))
    parser.add_argument("--adapter", action="append", default=[], metavar="MODULE",
                        help="trusted in-process scene module, repeat for multiple extensions")
    sub = parser.add_subparsers(dest="command", required=True)
    online = sub.add_parser("run")
    online.add_argument("plan", type=Path)
    offline = sub.add_parser("replay")
    offline.add_argument("source", type=Path)
    offline.add_argument("--service-id", required=True)
    offline.add_argument("--run-id", required=True)
    for p in (online, offline):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--upstream", default=os.getenv("OTB_UPSTREAM"))
    verify = sub.add_parser("check")
    verify.add_argument("folder", type=Path)
    verify.add_argument("--source", type=Path, help="verify a replay against its captured online batch")
    sub.add_parser("analyze").add_argument("folder", type=Path)
    cap = sub.add_parser("capacity")
    cap.add_argument("policy", type=Path)
    cap.add_argument("folders", nargs="+", type=Path)
    sub.add_parser("list").add_argument("--scene")
    args = parser.parse_args()
    os.umask(0o077)
    adapters = extensions(args.adapter)
    if args.command == "list":
        import subprocess
        require(args.scene in {None, "research", "gaming", *adapters}, "unknown scenario")
        if args.scene in (None, "research"):
            subprocess.run([default_research_python(),
                            "-B", "-m", "runtime", "--list-cases", "--case", "all"], cwd=RESEARCH, check=True,
                           env=dict(os.environ, OTB_RESEARCH_PACKS=research_packs()))
        if args.scene in (None, "gaming"):
            for (group, case), n in catalogue().items():
                print(case, group, n, sep="\t")
        for name, adapter in adapters.items():
            if args.scene in (None, name):
                for key in adapter_cases(adapter):
                    print(key, name, sep="\t")
        return
    if args.command == "check":
        result = check(args.folder, adapters)
        if args.source:
            from .replay import coverage
            check(args.source, adapters)
            result["replay_inputs_by_scene"] = coverage(args.source, args.folder)
    elif args.command == "analyze":
        _, _, result = details(args.folder, adapters)
    elif args.command == "capacity":
        result = capacity((details(p, adapters) for p in args.folders),
                          json.loads(args.policy.read_text(encoding="utf8")))
    elif args.command == "replay":
        from .replay import replay
        check(args.source, adapters)
        result = asyncio.run(replay(args.source, args.out, args.upstream, args.service_id, args.run_id))
    else:
        result = asyncio.run(run(expand(json.loads(args.plan.read_text(encoding="utf8"))), args.out, args.upstream, adapters))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
