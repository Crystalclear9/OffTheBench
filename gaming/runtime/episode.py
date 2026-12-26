"""Gaming entry point: JSONL cases + independent arrival schedule + one event stream per episode."""

import argparse
import asyncio
import json
import math
import secrets
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import psutil

from runtime.cases import judge, load_cases
from runtime.games import GAMES
from runtime.gateway import CONTROLS, FREE, PAID, Gateway
from runtime.client import launch
from runtime.tasks import ROOT


def encode(x):
    return json.dumps(x, default=lambda n: n.item(), ensure_ascii=False)


def save(path, obj):
    path.write_text(encode(obj) + "\n", encoding="utf8")


class Episode:
    def __init__(self, task, out, mode, period, planned, harness="opencode", *, service=None):
        self.harness = harness
        self.task, self.out, self.mode, self.period, self.planned = task, out, mode, period, planned
        self.world = GAMES[task.environment](task)
        self.tokens = {secrets.token_hex(24): f"P{i}" for i in range(task.participants)}
        self.inbox = {p: [] for p in self.tokens.values()}
        self.owner = list(task.initial_state.get("owners", self.tokens.values()))
        self.invites = {p: asyncio.Event() for p in self.tokens.values()}
        self.sessions = {}
        for p in self.owner:
            self.invites[p].set()
        self.offers = {}
        self.queues = [""] * task.participants
        self.source = [None] * task.participants
        self.walks = set()
        self.blocked = set()
        self.processes = {}
        self.service = service
        self.gateway = Gateway(self) if service is None else None
        self.error = None
        self.counter = 0
        self.stop = asyncio.Event()
        self.handlers = set()
        self.evaluation = None

    def emit(self, kind, **fields):
        self.counter += 1
        event = dict(
            case_id=self.task.task_id,
            run_id=self.out.parent.name + "/" + self.out.name,
            event_id=self.counter,
            time=round(time.monotonic() - self.planned, 6),
            type=kind,
            **fields,
        )
        self.log.write(encode(event) + "\n")
        self.log.flush()
        return self.counter

    def action(self, p, op, args, aid):
        if self.stop.is_set():
            return {"ok": False, "reason": "episode finished"}
        if op in ("observe", "wait"):
            return {
                "ok": True,
                "tick": self.world.tick,
                "state": self.world.snapshot(),
                "controls": [self.world.view(i) for i, who in enumerate(self.owner) if who == p]
                if hasattr(self.world, "view")
                else None,
                "owners": self.owner,
                "standby": [q for q, invitation in self.invites.items() if not invitation.is_set()],
                "offers": self.offers,
                "messages": self.inbox[p][-15:],
                "remaining": [len(q) for q in self.queues],
            }
        seat = args.get("seat")
        q = args.get("to")
        if op in ("tell", "offer") and (q not in self.inbox or p == q):
            return {"ok": False, "reason": "invalid recipient"}
        if op == "tell":
            self.inbox[q].append({"from": p, "message": str(args["message"])[:1000], "id": aid})
            return {"ok": True, "sent": q}
        if type(seat) != int or not 0 <= seat < len(self.owner):
            return {"ok": False, "reason": "invalid seat"}
        if op == "accept" and self.offers.get(seat) == p:
            old = self.owner[seat]
            self.owner[seat] = p
            self.queues[seat] = ""
            self.offers.pop(seat)
            self.emit("team.transfer", seat=seat, previous=old, player=p, action_id=aid)
            return {"ok": True, "owner": p}
        if self.owner[seat] != p:
            return {"ok": False, "reason": "no control"}
        if op == "offer":
            self.offers[seat] = q
            self.inbox[q].append({"from": p, "offer": seat, "id": aid})
            if not self.invites[q].is_set():
                self.emit("team.invite", player=p, member=q, seat=seat, action_id=aid)
                self.invites[q].set()
            return {"ok": True, "offered": seat}
        if op == "play":
            seq = args["moves"]
            if isinstance(seq, str) and 0 < len(seq) <= self.world.limit:
                seq = self.world.compile_moves(seat, seq)
                if seq is None:
                    return {
                        "ok": False,
                        "reason": "unreachable station",
                        "controls": self.world.view(seat),
                    }
                if seq != args["moves"] and hasattr(self.world, "position"):
                    self.walks.add(aid)
            if (
                not isinstance(seq, str)
                or not 0 < len(seq) <= self.world.limit
                or set(seq) - set(self.world.alphabet)
            ):
                return {"ok": False, "reason": "invalid moves; alphabet " + self.world.alphabet}
            if self.queues[seat]:
                self.emit(
                    "game.superseded",
                    seat=seat,
                    action_id=self.source[seat],
                    remaining=len(self.queues[seat]),
                )
            self.queues[seat] = seq
            self.source[seat] = aid
            return {"ok": True, "accepted": len(seq), "moves": seq, "next_tick": self.world.tick + 1}
        return {"ok": False, "reason": "invalid operation or missing offer"}

    async def handle(self, reader, writer):
        self.handlers.add(asyncio.current_task())
        try:
            token, op, args = json.loads(await asyncio.wait_for(reader.readline(), 5))
            p = self.tokens[token]
            aid = self.emit("game.submit", player=p, op=op, args=args, tick=self.world.tick)
            if op == "wait":
                await asyncio.sleep(min(2, self.period * 3))
            reply = self.action(p, op, args, aid)
            if op == "play" and reply.get("accepted") and self.period and hasattr(self.world, "view"):
                seat = args["seat"]
                while not self.stop.is_set() and self.queues[seat] and self.source[seat] == aid:
                    await asyncio.sleep(0.05)
                reply.update(tick=self.world.tick, controls=self.world.view(seat))
                if aid in self.blocked:
                    reply.update(interrupted="path blocked; read current position and retry")
            self.emit("game.receipt", player=p, op=op, action_id=aid, result=reply)
            writer.write((encode(dict(reply, action_id=aid)) + "\n").encode())
            await writer.drain()
        except (TimeoutError, ValueError, KeyError, TypeError, ConnectionError):
            return
        finally:
            writer.close()
            self.handlers.discard(asyncio.current_task())

    def sample(self):
        procs = [psutil.Process(), *self.processes.values()]
        rss = cpu = 0
        for proc in procs:
            try:
                rss += proc.memory_info().rss
                c = proc.cpu_times()
                cpu += c.user + c.system
            except psutil.Error:
                continue
        self.emit(
            "system.sample",
            scope="shared_runner_plus_episode_cli",
            rss=rss,
            cpu_seconds=cpu,
            active_cli=len(self.processes),
        )

    async def sampler(self):
        while not self.stop.is_set():
            self.sample()
            await asyncio.sleep(0.5)

    async def clock(self):
        origin = time.monotonic()
        while not self.stop.is_set() and not self.world.done:
            target = origin + (self.world.tick + 1) * self.period
            await asyncio.sleep(max(0, target - time.monotonic()))
            if self.stop.is_set():
                break
            actions = [q[:1] or "." for q in self.queues]
            ids = [i if q else None for i, q in zip(self.source, self.queues)]
            self.queues = [q[1:] for q in self.queues]
            lag = time.monotonic() - target
            walkers = {
                i: self.world.position(i)
                for i, k in enumerate(ids)
                if k in self.walks and self.queues[i]
            }
            self.world.step(actions)
            for i, position in walkers.items():
                if position == self.world.position(i):
                    self.queues[i] = ""
                    self.blocked.add(ids[i])
                    self.emit("game.blocked", seat=i, action_id=ids[i])
            self.emit(
                "world.step",
                tick=self.world.tick,
                actions=actions,
                native=getattr(self.world, "native", None),
                action_ids=ids,
                lag=lag,
                state=self.world.snapshot(),
                done=self.world.done,
            )
            if self.world.tick % 10 == 1:
                self.sample()
        self.stop.set()

    async def member(self, p, token, cwd):
        while not self.stop.is_set():
            await self.invites[p].wait()
            if self.stop.is_set():
                return
            await launch(self, p, token, cwd)
            if self.service is None or self.harness != "opencode":
                return
            # A CLI can finish while its queued moves are still executing.
            # Keep the seat, but let a later offer resume the same session.
            self.invites[p].clear()

    async def team(self, tmp):
        jobs = []
        sampler = asyncio.create_task(self.sampler())
        listener = await asyncio.start_server(self.handle, "127.0.0.1", 0)
        self.port = listener.sockets[0].getsockname()[1]
        try:
            if self.gateway:
                await self.gateway.start()
            for token, p in self.tokens.items():
                cwd = Path(tmp) / p
                cwd.mkdir()
                jobs.append(asyncio.create_task(self.member(p, token, cwd)))
            if self.mode == "fixture" and self.period == 0:
                # Only transport checks use a starting barrier, never an online game.
                await asyncio.gather(*jobs)
                if not all(self.queues) or not self.gateway.requests:
                    raise RuntimeError("fixture did not drive every seat")
                await self.clock()
            else:
                clock = asyncio.create_task(self.clock())
                jobs.append(clock)
                pending = set(jobs)
                while not self.stop.is_set():
                    finished, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                    for job in finished:
                        job.result()
                if self.gateway and not self.gateway.requests:
                    raise RuntimeError("No gateway requests observed; cannot validate inference")
                if self.service is not None and self.world.done and not self.error:
                    # Expose the actual verified result before waiting for the CLIs to exit.
                    self.evaluation = self.evaluate_world()
        finally:
            self.stop.set()
            if jobs and self.mode == "paid" and self.world.done:
                await asyncio.wait(jobs, timeout=0.65)
            sampler.cancel()
            await asyncio.gather(sampler, return_exceptions=True)
            listener.close()
            await listener.wait_closed()
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            if self.handlers:
                await asyncio.gather(*list(self.handlers), return_exceptions=True)
            if self.gateway:
                await self.gateway.close()

    def evaluate_world(self):
        evidence = self.world.snapshot()
        save(self.out / "evidence.json", evidence)
        passed, score = judge(self.task, evidence, self.world.tick)
        status = "success" if passed else "incomplete"
        self.emit("evaluation.finished", status=status, score=score)
        return status, score

    async def run(self):
        self.out.mkdir(parents=True)
        print(self.out, flush=True)
        save(
            self.out / "config.json",
            {
                "task": asdict(self.task),
                "mode": self.mode,
                "harness": self.harness,
                "period": self.period,
                "model": self.service["model"] if self.service else
                         {"free": "opencode/" + FREE, "paid": "deepseek/" + PAID}.get(self.mode),
            },
        )
        status, score = "error", None
        with (self.out / "events.jsonl").open("w", encoding="utf8") as self.log:
            self.emit("task.arrived", unix_time=time.time(), mode=self.mode)
            try:
                self.world.open()
                self.emit("world.ready", state=self.world.snapshot())
                async with asyncio.timeout(self.task.timeout):
                    if self.mode == "control":
                        self.queues = CONTROLS[self.task.source_id].copy()
                        await self.clock()
                    else:
                        with tempfile.TemporaryDirectory() as tmp:
                            await self.team(tmp)
                if self.error or not self.world.done:
                    raise RuntimeError(self.error or "unfinished world")
                status, score = self.evaluation or self.evaluate_world()
            except Exception as exc:  # noqa: BLE001 - a failed episode must remain in the batch denominator
                self.error = self.error or f"{type(exc).__name__}: {exc}"
                status = "timeout" if isinstance(exc, TimeoutError) else "error"
                self.emit("run.failed", reason=self.error)
            finally:
                self.world.close()
                self.emit("world.closed")
            result = {
                "harness": self.harness,
                "case_id": self.task.task_id,
                "run_id": self.out.parent.name + "/" + self.out.name,
                "mode": self.mode,
                "status": status,
                "tick": self.world.tick,
                "score": score,
                "error": self.error,
                "duration": time.monotonic() - self.planned,
            }
            save(self.out / "verdict.json", result)
            print(encode(result), flush=True)
            return status


async def main(args):
    if args.harness != "opencode" and args.mode != "paid":
        raise ValueError("Codex and Copilot currently require --mode paid (DeepSeek 1214)")
    cases = load_cases(args.dataset)
    plan = json.loads(args.plan.read_text(encoding="utf8")) if args.plan else [[0, args.case]]
    if not plan or any(
        key not in cases or not math.isfinite(offset) or offset < 0 for offset, key in plan
    ):
        raise ValueError("unknown case or invalid offset")
    if args.period < 0 or not math.isfinite(args.period):
        raise ValueError("invalid tick period")
    if args.mode in ("control", "fixture") and any(key not in CONTROLS for _, key in plan):
        raise ValueError("case has no offline control")
    if args.mode in ("free", "paid") and args.period <= 0:
        raise ValueError("online mode requires a positive independent tick period")
    epoch = time.monotonic()
    batch = ROOT / "runs" / (time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3))
    batch.mkdir(parents=True)
    save(batch / "plan.json", plan)

    async def dispatch(i, offset, key):
        planned = epoch + offset
        await asyncio.sleep(max(0, planned - time.monotonic()))
        return await Episode(
            cases[key], batch / f"{i:02}-{key}", args.mode, args.period, planned, args.harness
        ).run()

    return await asyncio.gather(*(dispatch(i, *r) for i, r in enumerate(plan)))
