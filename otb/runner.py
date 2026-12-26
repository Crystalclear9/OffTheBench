"""Run one open-loop batch with a registry of async run_one(case_ref, ctx) functions."""
import asyncio
import json
from hashlib import sha256
from contextlib import AsyncExitStack
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Awaitable, Callable

from .gateway import Gateway
from .report import check_batch, require, validate_plan, valid_time


@dataclass(frozen=True)
class Verdict:
    status: str
    evidence_ref: str | None = None  # Path relative to this episode's directory.
    delivery_id: str | None = None   # The version that passed the scene's own verifier.
    reason: str = ""


@dataclass(frozen=True)
class Pending:
    """A frozen version to verify only after the last online job."""
    delivery_id: str
    verify: Callable[[], Awaitable[Verdict]]


class Context:
    def __init__(self, plan, slot, workdir, gateway, epoch, log):
        self.episode_id = slot["episode_id"]
        self.model = plan["model"]
        self.slot = deepcopy(slot)
        self.options = deepcopy(slot.get("options", {}))
        self.workdir = workdir
        self.service_id = plan["service_id"]
        self.planned_at = epoch + slot["at_s"]
        self.deadline = self.planned_at + slot["timeout_s"]
        self.cleanup = AsyncExitStack()
        self._gateway = gateway
        self._epoch = epoch
        self._stream = log
        self._counter = 0
        self._visible = {}
        self.phase = "online"
        self.model_requests = 0
        self.successful_requests = 0
        self.replay_successes = set()
        self.request_limit_hit = False
        self.capture = plan.get("capture", False)
        self.request_limit = slot.get("request_limit", plan.get("request_limit"))
        self._needs = set()
        self._finished = False
        self._urls = {}
        self._ids = dict(run_id=plan["run_id"], clock_id=plan["clock_id"],
                         episode_id=slot["episode_id"], scenario=slot["scenario"])

    def base_url(self, member="team"):
        """Give an actual client this endpoint. Use 'team' when members are opaque."""
        require(not self._finished and isinstance(member, str) and member, "invalid member or closed episode")
        if member not in self._urls:
            self._urls[member] = self._gateway.bind(self, member)
        return self._urls[member]

    def _now(self):
        return perf_counter() - self._epoch

    def remaining_s(self):
        """Duration suitable for asyncio.timeout or a child process, never an absolute loop time."""
        return max(0.0, self.deadline - perf_counter())

    def _log(self, kind, **data):
        if self.phase == "audit" and not kind.startswith(("audit.", "task.")):
            kind = "audit." + kind
        record = {**data, **self._ids, "event_id": self._counter + 1, "t_s": self._now(), "type": kind}
        self._stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()
        self._counter += 1
        return self._counter

    def emit(self, kind, **data):
        """Log a scene event, returning its episode-local ID for later references."""
        require(not self._finished and not kind.startswith(("inference.", "gateway.", "task.", "delivery.")),
                "reserved event or closed episode")
        if kind in ("need.used", "need.withdrawn"):
            require(data.get("need_event") in self._needs, "reference the original need.open")
        ref = self._log(kind, **data)
        if kind == "need.open":
            self._needs.add(ref)
        return ref

    def dependency(self, before_turn: str, after_turn: str, *, call_id: str | None = None):
        """Link two X-OTB-Turn labels in this episode for fixed-work replay.

        Use a call_id for a child dispatched while the parent is still streaming.
        """
        require(all(isinstance(t, str) and t.strip() for t in (before_turn, after_turn))
                and before_turn != after_turn, "distinct turn IDs required")
        require(call_id is None or (isinstance(call_id, str) and call_id), "invalid tool ID")
        return self.emit("request.dependency", before=before_turn, after=after_turn, call=call_id)

    def available(self, delivery_id):
        """Mark a user-visible version. Only the version accepted by the verifier counts."""
        require(self.phase == "online" and not self._finished and isinstance(delivery_id, str) and delivery_id and delivery_id not in self._visible,
                "expected a new delivery ID")
        self._visible[delivery_id] = self._now()
        self._log("delivery.available", delivery_id=delivery_id, available_s=self._visible[delivery_id])


RunOne = Callable[[str, Context], Awaitable[Verdict | Pending]]


def outcome(ctx, verdict, end, root):
    require(isinstance(verdict, Verdict), "expected Verdict")
    require(isinstance(verdict.reason, str), "reason must be a string")
    require(verdict.status in {"accepted", "replayed", "incomplete", "timeout", "error", "rejected",
                               "unverified", "cancelled"}, "unexpected outcome")
    available = ctx._visible.get(verdict.delivery_id)
    evidence = None
    if verdict.evidence_ref:
        require(not Path(verdict.evidence_ref).is_absolute(), "relative evidence path required")
        path = (ctx.workdir / verdict.evidence_ref).resolve()
        if path.is_relative_to(ctx.workdir) and path.is_file() and path.stat().st_size:
            evidence = path.relative_to(root).as_posix()
    state, reason = verdict.status, verdict.reason
    if state == "accepted" and (available is None or not evidence):
        state, reason = "unverified", "missing matching delivery or evidence"
    if state == "replayed" and not evidence:
        state, reason = "unverified", "missing replay receipt"
    return dict(**ctx._ids, status=state, reason=reason, terminal_s=end, evidence_ref=evidence,
                delivery_id=verdict.delivery_id, available_s=available if state == "accepted" else None)


async def run_batch(plan: dict, scenes: dict[str, RunOne], output: Path, *, upstream: str, api_key=None):
    """Run trusted scene adapters. The caller supplies the service URL separately from the saved plan."""
    require(plan["mode"] == "online", "run_batch requires online mode")
    return await _execute(plan, scenes, output, upstream=upstream, api_key=api_key)


async def _execute(plan, scenes, output, *, upstream, api_key):
    plan = json.loads(json.dumps(plan, allow_nan=False))
    plan["report_version"] = 2
    require(isinstance(plan.get("model"), str) and plan["model"].strip(), "model required")
    for slot in plan["episodes"]:
        slot.setdefault("timeout_s", plan.get("timeout_s"))
        require(valid_time(slot["timeout_s"]) and slot["timeout_s"] > 0, "timeout_s required")
        require(callable(scenes.get(slot["scenario"])), f"no adapter for {slot['scenario']}")
    slots = validate_plan(plan)
    audit_limit = plan.get("audit_timeout_s", 300)
    require(valid_time(audit_limit) and audit_limit > 0, "invalid audit timeout")
    require(type(plan.get("capture", False)) is bool, "invalid capture")
    for slot in slots.values():
        cap = slot.get("request_limit", plan.get("request_limit"))
        require(cap is None or (type(cap) is int and cap > 0), "invalid request_limit")
    root = Path(output).resolve()
    require(type(plan.get("forward_metadata", False)) is bool, "invalid forward_metadata")
    gateway = Gateway(upstream, plan["model"], api_key, plan.get("request_defaults"),
                      plan.get("forward_metadata", False))
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    (root / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf8")

    waiting = []

    async def release(ctx):
        ctx._finished = True
        await gateway.detach(ctx)
        try:
            async with asyncio.timeout(12):
                await ctx.cleanup.aclose()
        except Exception as exc:
            ctx._log("resource.cleanup_failed", reason=type(exc).__name__)
            return type(exc).__name__

    def finish(ctx, result, end, error, **info):
        if result.status == ("replayed" if plan["mode"] == "online" else "accepted"):
            result = Verdict("unverified", reason="wrong verdict type for this mode")
        if (plan.get("require_inference", plan.get("profile") == "live")
                and result.status == "accepted" and not ctx.successful_requests):
            result = Verdict("unverified", reason="no successful online inference")
        try:
            row = outcome(ctx, result, end, root)
            if row["evidence_ref"]:
                row["evidence_sha256"] = sha256((root / row["evidence_ref"]).read_bytes()).hexdigest()
        except (TypeError, ValueError, OSError, RuntimeError) as exc:
            row = outcome(ctx, Verdict("error", reason=type(exc).__name__), end, root)
        row.update(info)
        row["online_end_s"] = end
        ctx._log("task.terminal", status=row["status"])
        if error:
            row["cleanup_error"] = error
        row["closed_s"] = ctx._now()
        verdicts.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        verdicts.flush()

    async def verify(ctx, pending, end, error):
        ctx.phase = "audit"
        ctx._finished = False
        ctx.deadline = perf_counter() + audit_limit
        ctx.cleanup = AsyncExitStack()
        ctx._urls.clear()
        start = ctx._now()
        ctx._log("audit.start", delivery_id=pending.delivery_id)
        result = Verdict("cancelled")
        try:
            async with asyncio.timeout(audit_limit):
                outcome_candidate = await pending.verify()
                require(isinstance(outcome_candidate, Verdict), "expected Verdict from verifier")
                result = outcome_candidate
                if result.status == "accepted" and result.delivery_id != pending.delivery_id:
                    result = Verdict("unverified", reason="changed delivery during audit")
        except TimeoutError:
            result = Verdict("unverified", reason="audit timeout")
        except Exception as exc:
            result = Verdict("unverified", reason="audit: " + type(exc).__name__)
        finally:
            ctx._log("audit.end", status=result.status)
            reason = await release(ctx)
            finish(ctx, result, end, error or reason, audit_started_s=start,
                   audit_ended_s=ctx._now(), submitted_s=ctx._visible[pending.delivery_id])

    async def dispatch(index, slot):
        # Event-loop timers can wake early, especially on Windows. Check the measurement clock.
        while (delay := slot["at_s"] - (perf_counter() - epoch)) > 0:
            await asyncio.sleep(delay)
        workdir = root / "episodes" / f"{index:05d}"
        ctx = Context(plan, slot, workdir, gateway, epoch, events)
        ctx._log("task.arrived", planned_s=slot["at_s"], case_ref=slot["case_ref"])
        result = Verdict("cancelled")
        try:
            workdir.mkdir(parents=True)
            async with asyncio.timeout(ctx.remaining_s()):
                if not ctx.remaining_s():
                    raise TimeoutError
                value = await scenes[slot["scenario"]](slot["case_ref"], ctx)
                if not ctx.remaining_s():
                    raise TimeoutError
                require(isinstance(value, (Pending, Verdict)), "expected Verdict or Pending")
                if isinstance(value, Pending):
                    require(value.delivery_id in ctx._visible, "pending version not delivered")
                result = value
        except TimeoutError:
            result = Verdict("timeout")
        except Exception as exc:
            result = Verdict("error", reason=type(exc).__name__)
        finally:
            end = ctx._now()
            ctx._log("task.online_end")
            error = await release(ctx)
            if isinstance(result, Pending):
                waiting.append((ctx, result, end, error))
            else:
                finish(ctx, result, end, error)

    event_file, verdict_file = root / "events.jsonl", root / "verdicts.jsonl"
    async with gateway:
        with event_file.open("x", encoding="utf8") as events, verdict_file.open("x", encoding="utf8") as verdicts:
            epoch = perf_counter()
            async with asyncio.TaskGroup() as jobs:
                for i, slot in enumerate(slots.values()):
                    jobs.create_task(dispatch(i, slot))
            async with asyncio.TaskGroup() as audits:
                for record in waiting:
                    audits.create_task(verify(*record))
    with event_file.open(encoding="utf8") as events, verdict_file.open(encoding="utf8") as verdicts:
        report = check_batch(plan, map(json.loads, events), map(json.loads, verdicts))
    (root / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    return report
