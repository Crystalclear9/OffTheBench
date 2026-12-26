"""Run independent commissions through shared local services."""

import argparse
import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from urllib.parse import urlsplit

from queries import CASES, select_cases

from . import ROOT
from .adapter import ChatCompletions, JsonAgent
from .batch import run_batch
from .evidence import save
from .library import Library
from .opencode import OpenCode, generation_options, model_limits
from .report import index
from .sandbox import DEFAULT_MEMORY_GIB, DEFAULT_THREADS, Pool
from .team import Team
from .telemetry import read_telemetry
from .workload import from_trace


def shared_endpoint():
    def endpoint(url):
        parts = urlsplit(url)
        host = "localhost" if parts.hostname in {"127.0.0.1", "::1"} else parts.hostname
        return host, parts.port or (443 if parts.scheme == "https" else 80)

    url = os.environ["OTB_BASE_URL"]
    return endpoint(url) == endpoint(os.getenv("OTB_JUDGE_BASE_URL") or url)


def validate_formal(args):
    if not (args.live or args.opencode) or args.collaboration != "mas":
        raise ValueError("Formal MAS runs require --live or --opencode and --collaboration mas")
    if not args.trace or os.getenv("OTB_METADATA") != "1" or os.getenv("OTB_STREAM", "1") != "1":
        raise ValueError("Formal runs require --trace, OTB_METADATA=1 and streaming")

    if not os.getenv("OTB_MODEL"):
        raise ValueError("Configure OTB_MODEL")
    for prefix in ("OTB_", "OTB_JUDGE_"):
        url = urlsplit(os.getenv(prefix + "BASE_URL") or os.getenv("OTB_BASE_URL", ""))
        if not url.hostname or url.scheme not in {"http", "https"}:
            raise ValueError(f"Configure {prefix}BASE_URL")
    judge = os.getenv("OTB_JUDGE_MODEL", "").strip()
    if (shared_endpoint() and (not judge or judge == os.environ["OTB_MODEL"])
            and not getattr(args, "allow_same_judge", False)):
        raise ValueError("Set a distinct OTB_JUDGE_MODEL or OTB_JUDGE_BASE_URL, or use --allow-same-judge")


async def main(args):
    default = "all" if args.list_cases or args.difficulty else next(iter(CASES))
    cases = select_cases(args.case or [default], args.difficulty)
    if args.list_cases:
        for name in cases:
            task = CASES[name]
            print(f"{name}\t{task.difficulty}\t{task.track}")
        return
    if not (args.live or args.opencode) and any(getattr(CASES[k], "live_only", False) for k in cases):
        raise ValueError("Imported research data requires --live or --opencode")
    if (args.opencode and len(cases) == 1 and args.deadline is None
            and args.case_timeout is None and os.getenv("OTB_MODEL") == "Qwen4-35B-A3B-FP8"):
        args.deadline = 1680
        args.case_timeout = 1770
        if args.evaluation_timeout is None:
            args.evaluation_timeout = 300
    library = Library()
    if args.experiment_timeout is not None and not (0 < args.experiment_timeout < float("inf")):
        raise ValueError("Use a positive finite experiment timeout in seconds")
    pool = Pool(
        args.slots,
        timeout=args.experiment_timeout,
        threads=args.cpu_threads,
        memory_gib=args.memory_gib,
    )
    if args.search:
        print(json.dumps(library.search(args.search), indent=2, ensure_ascii=False))
        return
    if args.formal:
        validate_formal(args)
    audit = "full" if args.full_audit else "sample" if args.formal else "quick"
    async with AsyncExitStack() as stack:
        factory = None
        services = {}
        if args.live or args.opencode:
            for role in ([None] if audit == "quick" else [None, "judge"]):
                service = services[role] = ChatCompletions.from_env(role)
                stack.push_async_callback(service.client.aclose)
            # The reviewer has its own dialogue, on the same measured backend.
            services["reviewer"] = services[None]

            def factory(member):
                return JsonAgent(services.get(member, services[None]))

        records = await run_batch(
            cases,
            library,
            pool,
            factory,
            full_data=args.full_data,
            deadline=args.deadline,
            case_timeout=args.case_timeout,
            evaluation_timeout=args.evaluation_timeout,
            evaluation_pool=pool.offline_pool(args.audit_slots),
            team_type=OpenCode if args.opencode else Team,
            collaboration=args.collaboration,
            arrivals=args.arrivals,
            audit=audit,
        )
        for record in records:
            run = ROOT / "runs" / record["id"]
            if args.opencode:
                record["output_limit"] = generation_options().get("max_tokens")
                record["opencode_limits"] = model_limits()
            if args.telemetry:
                try:
                    telemetry = read_telemetry(run, args.telemetry)
                    save(run / "telemetry.json", telemetry)
                    record["telemetry"] = telemetry
                except (OSError, ValueError) as exc:
                    record["telemetry_error"] = str(exc)
            if services:
                record["formal"] = args.formal
                if "judge" in services:
                    record["same_judge"] = shared_endpoint() and services["judge"].model == services[None].model
                record["models"] = {k or "team": s.model for k, s in services.items()}
                record["uses_team_url"] = {
                    role: service.client.base_url == services[None].client.base_url
                    for role, service in services.items() if role
                }
                if args.trace:
                    try:
                        result = from_trace(run, args.trace)
                        record["collaboration"].update(result["collaboration"])
                        record["preflight_input_share"] = result["preflight_input_share"]
                    except (OSError, ValueError) as exc:
                        record["workload_error"] = str(exc)
            save(run / "summary.json", record)
        index(records)
        for record in records:
            print(json.dumps(record), flush=True)
        if any(r["status"] not in {"validated", "accepted"} for r in records):
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=[*CASES, "A", "B", "C", "core", "all"], action="append",
                        help="Repeat for concurrent independent projects sharing the online pool")
    parser.add_argument("--difficulty", choices=("easy", "medium", "hard"),
                        help="Filter the selected cases (default all) by commission difficulty")
    parser.add_argument("--list-cases", action="store_true",
                        help="List matching instances with difficulty and track, without starting a run")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--opencode", action="store_true")
    parser.add_argument("--full-data", action="store_true",
                        help="Use the full public panel for the selected topic")
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--audit-slots", type=int, choices=(1, 2),
                        help="Shared offline slots, capped by --slots (default up to two disjoint CPU sets)")
    parser.add_argument("--cpu-threads", type=int, default=DEFAULT_THREADS,
                        help="Logical CPUs per experiment, including replay")
    parser.add_argument("--memory-gib", type=int, default=DEFAULT_MEMORY_GIB,
                        help="Address space per experiment in GiB")
    parser.add_argument("--experiment-timeout", type=float,
                        help="Wall-clock seconds per sandbox experiment (default unlimited)")
    parser.add_argument("--collaboration", choices=("mas", "static", "auto", "single"), default="mas",
                        help="Research team policy for --live and --opencode")
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--case-timeout", type=float,
                        help="Shared research and evaluation budget in seconds for one case")
    parser.add_argument("--evaluation-timeout", type=float,
                        help="Seconds per project for offline checks including queue time (default unlimited)")
    parser.add_argument("--arrivals", type=json.loads, help="JSON offsets in seconds or an interval/burst or Poisson plan")
    parser.add_argument("--trace", type=Path, action="append",
                        help="Path to HTTP trace, repeat for separate services")
    parser.add_argument("--full-audit", action="store_true",
                        help="Run final review and reproduce every cited experiment and dependency")
    parser.add_argument("--formal", action="store_true",
                        help="Run MAS with streaming trace collection, final review and sampled reproduction")
    parser.add_argument("--allow-same-judge", action="store_true",
                        help="Explicitly allow a formal check with the same model and endpoint")
    parser.add_argument("--telemetry", type=Path, help="Timestamped GPU and engine sampler log")
    parser.add_argument("--search")
    try:
        asyncio.run(main(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
