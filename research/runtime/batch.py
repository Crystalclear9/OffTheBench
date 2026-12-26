"""Release research projects on schedule and evaluate deliveries off the online pool."""

import asyncio
import json
import math
import random
import time

from .assessment import JudgeFormatError, bind_document, check, packet
from .evidence import digest, save
from .project import Project, signing_key
from .sandbox import Pool
from .team import Team
from .workload import sandbox_metrics, task_metrics


class NoSubmission(RuntimeError):
    """A clean CLI exit without a valid delivery, including after one reminder."""


def arrival_times(count, plan):
    """Seconds from batch release. The first generated arrival is at zero."""
    if plan is None:
        return [0.0] * count
    if isinstance(plan, list):
        times = plan
    elif not isinstance(plan, dict):
        raise ValueError("Use an arrival plan object or a list of offsets")
    elif "rate" in plan:
        rng = random.Random(plan.get("seed", 0))
        rate = plan["rate"]
        if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("rate must be positive")
        times = [0.0]
        for _ in range(1, count):
            times.append(times[-1] + rng.expovariate(rate))
    else:
        size = plan.get("burst", 1)
        if (type(size) is not int or size < 1 or not isinstance(plan.get("interval_s"), (int, float))
                or plan["interval_s"] < 0):
            raise ValueError("Use interval_s and a positive integer burst size")
        times = [i // size * plan["interval_s"] for i in range(count)]
    if len(times) != count or any(not isinstance(t, (int, float)) or not math.isfinite(t) or t < 0 for t in times):
        raise ValueError("Give one nonnegative arrival time per instance")
    return times


async def deliver(project, team, deadline):
    started = time.monotonic()
    try:
        if team:
            project.event("organization", policy=team.collaboration, required=team.required_delegates)
        async with asyncio.timeout(deadline):
            final = await (team.research() if team else project.task.pilot(project))
    finally:
        project.research_s = time.monotonic() - started
        project.event("research_end", research_s=project.research_s)
    elapsed = project.research_s
    project.event("delivered")
    bind_document(project, "final", final)
    (project.run / "paper.md").write_text(final["paper"])
    save(project.run / "claims.json", final["claims"])
    save(project.run / "responses.json", final["responses"])
    return final, elapsed


async def evaluate(project, team, delivery, deadline, *, audit="full", mode=None, evaluation_timeout=None):
    run = project.run
    record = dict(
        id=run.name,
        instance=project.instance,
        commission=project.task.commission,
        difficulty=project.task.difficulty,
        brief_sha256=digest(project.brief),
        track=project.task.track,
        mode=mode or (team.mode if team else "pilot"),
        audit=audit,
        deadline_s=deadline,
        evaluation_timeout_s=evaluation_timeout,
        research_s=project.research_s,
        data_sha256=project.snapshot,
        data_scale=project.data_scale,
    )
    if hasattr(project, "case_timeout"):
        record["case_timeout_s"] = project.case_timeout
    if team:
        record["collaboration"] = dict(policy=team.collaboration, required=team.required_delegates)
    if hasattr(project, "arrival"):
        record["arrival"] = project.arrival
    if hasattr(project, "sandbox_config"):
        record["sandbox"] = project.sandbox_config
    try:
        if isinstance(delivery, BaseException):
            raise delivery
        final, record["delivered_s"] = delivery
        if team and team.final_credit is not None:
            record["collaboration"].update(team.final_credit)
        project.event("evaluation_start")
        started = time.monotonic()
        try:
            async with asyncio.timeout(evaluation_timeout):
                verdict = None
                if audit != "quick" and not team:
                    verdict = project.task.audit(packet(project, final, include_claims=True))
                result = await check(project, final, verdict, audit=audit, judge=team.judge if team else None)
        finally:
            record["evaluation_s"] = time.monotonic() - started
        save(run / "assessment.json", result)
        if audit == "quick":
            record["status"] = "validated" if result["validated"] else "validation_failed"
        else:
            record["status"] = "accepted" if result["accepted"] else "quality_failed"
    except JudgeFormatError as exc:
        record.update(status="evaluation_error", error=str(exc))
    except NoSubmission as exc:
        record.update(status="incomplete_no_submit", error=str(exc))
    except TimeoutError:
        record["status"] = (
            "evaluation_timeout" if "delivered_s" in record else "timeout"
        )
    except Exception as exc:
        record.update(status="error", error=repr(exc))
    finally:
        record["usage"] = project.usage()
        with (run / "events.jsonl").open() as stream:
            events = list(map(json.loads, stream))
        record["sandbox_usage"] = sandbox_metrics(events)
        if team:
            record["collaboration"].update(task_metrics(events))
        record["elapsed_s"] = time.monotonic() - project.start
        save(run / "summary.json", record)
        project.event("closed", **record)
        project.close()
    return record


async def run_batch(
    cases,
    library,
    pool,
    factory=None,
    *,
    full_data=False,
    deadline=None,
    case_timeout=None,
    team_type=Team,
    collaboration="mas",
    arrivals=None,
    audit="quick",
    evaluation_pool=None,
    evaluation_timeout=None,
):
    """Start independent projects with a shared worker pool."""
    if evaluation_timeout is not None and not (0 < evaluation_timeout < math.inf):
        raise ValueError("Use a positive finite evaluation timeout in seconds")
    if collaboration not in {"mas", "static", "auto", "single"}:
        raise ValueError("Choose mas, static, auto or single")
    if audit not in {"quick", "sample", "full"}:
        raise ValueError("Choose quick, sample or full validation")
    cases = list(cases)
    if case_timeout is not None:
        if len(cases) != 1 or arrivals is not None or not 0 < case_timeout < math.inf:
            raise ValueError("Use a positive finite case timeout with one case and no arrival plan")
        deadline = min(case_timeout, deadline) if deadline is not None else case_timeout
    times = arrival_times(len(cases), arrivals)
    key = signing_key()
    if evaluation_pool is None:
        evaluation_pool = pool.offline_pool() if isinstance(pool, Pool) else pool
    origin = time.monotonic()

    async def launch(case, at):
        if arrivals is not None:
            await asyncio.sleep(max(0, origin + at - time.monotonic()))
        p = await asyncio.to_thread(Project, case, library, pool, key, full_data=full_data)
        if isinstance(pool, Pool) and isinstance(evaluation_pool, Pool):
            p.sandbox_config = dict(online=pool.config(), offline=evaluation_pool.config())
        team = team_type(p, factory) if factory else None
        if team:
            team.collaboration = collaboration
        if arrivals is not None:
            p.arrival = dict(planned_s=at, actual_s=time.monotonic() - origin)
            p.event("arrival", **p.arrival)
        try:
            online = deadline
            if case_timeout is not None:
                online = min(deadline, max(0.0, case_timeout - (time.monotonic() - origin)))
            delivery = await deliver(p, team, online)
        except Exception as exc:
            delivery = exc
        return p, team, delivery

    # A separate judge endpoint can still compete for local CPU, memory and disk.
    # No offline work begins while another commission is in its online window.
    projects = await asyncio.gather(*(launch(c, at) for c, at in zip(cases, times, strict=True)))
    if case_timeout is not None:
        remaining = max(0.0, case_timeout - (time.monotonic() - origin))
        evaluation_timeout = remaining if evaluation_timeout is None else min(remaining, evaluation_timeout)
        projects[0][0].case_timeout = case_timeout
    for p, _, _ in projects:
        p.pool = evaluation_pool
    return await asyncio.gather(*(
        evaluate(p, t, d, deadline, audit=audit, evaluation_timeout=evaluation_timeout)
        for p, t, d in projects
    ))
