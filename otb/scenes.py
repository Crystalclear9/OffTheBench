"""Keep incompatible native packages in their own interpreters. One research pool per batch."""
import asyncio
import contextlib
from hashlib import sha256
import importlib
import re
import json
import os
from pathlib import Path
import signal
import sys

from .runner import Pending, Verdict
from .report import require, validate_plan

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "research"
GAMING = ROOT / "gaming"
WORKER = ROOT / "otb" / "_worker.py"


def default_research_python():
    local = RESEARCH / ".venv/bin/python"
    return os.getenv("OTB_RESEARCH_PYTHON") or (local if local.is_file() else sys.executable)


def game_packs():
    files = {key: GAMING / (key + ".jsonl") for key in ("cases", "extension", "levels")}
    for name in os.getenv("OTB_GAMING_PACKS", "").split(os.pathsep):
        if not name:
            continue
        path = Path(name).resolve()
        require(path.is_file() and path.suffix == ".jsonl" and path.stem not in files,
                "missing or duplicate gaming pack")
        files[path.stem] = path
    return files


def catalogue():
    rows = {}
    for name, path in game_packs().items():
        for line in path.read_text(encoding="utf8").splitlines():
            if line.strip():
                item = json.loads(line)
                key = name, item["game"] + "/" + item["id"]
                require(key not in rows, f"duplicate gaming case {key}")
                rows[key] = item["players"]
    return rows


def extensions(modules=()):
    """Load trusted, explicitly selected Python adapters. Plans contain only IDs and data."""
    result = {}
    for name in ("coding.scene", *modules):
        adapter = importlib.import_module(name)
        key = adapter.SCENARIO
        require(re.fullmatch(r"[a-z][a-z0-9_-]*", key) and key not in {"research", "gaming", *result},
                f"invalid or duplicate scenario: {key}")
        for attr in ("run_one", "validate", "cases", "verify"):
            require(callable(getattr(adapter, attr, None)), f"{name} lacks {attr}")
        result[key] = adapter
    return result


def check_receipt(path, row, slot, adapters):
    scene = slot["scenario"]
    if scene in adapters:
        require(adapters[scene].verify(path, row["delivery_id"], slot) is True,
                f"invalid {scene} delivery or receipt")
        return
    require(scene in ("gaming", "research"), f"load the trusted adapter for {scene}")
    data = json.loads(path.read_text(encoding="utf8"))
    require(data["version"] == row["delivery_id"] and data["accepted"] is True and data["case"] == slot["case_ref"],
            "invalid version or receipt")
    if scene == "research":
        inputs = ["paper.md", "claims.json", "responses.json", "review.json"]
        require(json.loads((path.parent / "assessment.json").read_text(encoding="utf8"))["accepted"],
                "bad assessment")
        digest = sha256(b"".join(sha256((path.parent / name).read_bytes()).digest()
                                for name in inputs)).hexdigest()
    else:
        digest = sha256((path.parent / "evidence.json").read_bytes()).hexdigest()
    require(data["version"] == digest, "changed delivery")


def check_options(plan, adapters=None):
    if adapters is None:
        adapters = extensions()
    validate_plan(plan)
    test = plan.get("profile", "live") == "check"
    require(plan.get("profile", "live") in ("live", "check"), "unknown profile")
    require(isinstance(plan.get("model"), str) and plan["model"], "model required")
    for k, default in [("context_tokens", 32768), ("max_tokens", 2048),
                       ("cpu_slots", 2), ("cpu_threads", 2)]:
        n = plan.setdefault(k, default)
        require(type(n) is int and n > 0, f"invalid {k}")
    require(plan["max_tokens"] < plan["context_tokens"], "invalid context limit")
    require(plan["cpu_slots"] <= 32 and plan["cpu_threads"] <= 64, "CPU budget out of range")
    for row in plan["episodes"]:
        scene, key, opts = row["scenario"], row["case_ref"], row.setdefault("options", {})
        if scene in adapters:
            adapters[scene].validate(key, opts, plan)
            continue
        allowed = {"research": ("client", "collaboration", "full_data", "tool_guidance", "show_input_schema"),
                   "gaming": ("client", "period_s", "dataset", "dataset_sha256", "tool_guidance")}
        require(scene in allowed and set(opts) <= set(allowed[scene]), "unsupported scene or option")
        require(type(opts.get("tool_guidance", False)) is bool, "invalid tool_guidance")
        require(type(opts.get("show_input_schema", False)) is bool, "invalid show_input_schema")
        require(not opts.get("show_input_schema") or opts.get("client","opencode") == "opencode",
                "schema display is an OpenCode option")
        client = opts.setdefault("client", ("pilot" if scene == "research" else "control") if test else "opencode")
        if scene == "gaming":
            require(client == ("control" if test else "opencode"), "gaming client/profile mismatch")
            name = opts.setdefault("dataset", "extension" if key == "flatland/rail-oncall" else "cases")
            require((name, key) in catalogue(), f"unknown gaming case {key}")
            # A plan can select only a pack explicitly registered by the operator.
            require(not test or name == "cases", "this game pack has no scripted control")
            fingerprint = sha256(game_packs()[name].read_bytes()).hexdigest()
            require(opts.setdefault("dataset_sha256", fingerprint) == fingerprint, "gaming dataset changed")
            period = opts.setdefault("period_s", 0 if test else 0.85)
            require(type(period) in (int, float) and (period >= 0 if test else period > 0), "invalid game period")
        else:
            require(client in (("pilot",) if test else ("opencode", "team")), "research client/profile mismatch")
            require(opts.setdefault("collaboration", "mas") in ("mas", "auto", "static", "single"),
                    "unknown collaboration mode")
            require(type(opts.setdefault("full_data", False)) is bool, "invalid data scale")
    plan["require_inference"] = not test


class Native:
    """The child owns native resources. The parent owns event timestamps and model access."""
    def __init__(self, scene, plan, log, python):
        self.scene, self.plan, self.log, self.python = scene, plan, log, python
        self.slots = {}
        self.proc = None

    async def start(self):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith("OTB_") and not any(x in k.upper() for x in
                   ("API_KEY", "PASSWORD", "SECRET", "TOKEN", "CREDENTIAL", "AUTHORIZATION"))}
        cfg = self.plan
        env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="",
                   OTB_MODEL=cfg["model"], OTB_METADATA="1", OTB_STREAM="1",
                   OTB_CONTEXT_LENGTH=str(cfg["context_tokens"]), OTB_OUTPUT_LENGTH=str(cfg["max_tokens"]),
                   OTB_SERVER_CONTEXT_LENGTH=str(cfg["context_tokens"]),
                   OTB_GENERATION=json.dumps({"temperature": 0, "max_tokens": cfg["max_tokens"]}),
                   OTB_SLOTS=str(cfg["cpu_slots"]), OTB_CPU_THREADS=str(cfg["cpu_threads"]))
        if os.getenv("OTB_TMPDIR"):
            env["OTB_TMPDIR"] = os.environ["OTB_TMPDIR"]
        if self.scene == "gaming":
            env["OTB_GAME_INDEX"] = json.dumps({name: str(p) for name, p in game_packs().items()})
        if self.scene == "research":
            env["MPLCONFIGDIR"] = str(RESEARCH / "assets/fonts")
        with self.log.open("ab") as log:
            self.proc = await asyncio.create_subprocess_exec(
                str(self.python), "-Bu", str(WORKER), cwd=RESEARCH if self.scene == "research" else GAMING,
                stdin=-1, stdout=-1, stderr=log, env=env, limit=2**22, start_new_session=True)
        self.ready = asyncio.get_running_loop().create_future()
        self.reader = asyncio.create_task(self.receive())
        async with asyncio.timeout(90):
            self.catalogue = await self.ready

    async def receive(self):
        try:
            async for line in self.proc.stdout:
                if not line.startswith(b"OTB\t"):
                    continue
                msg = json.loads(line[4:])
                if msg["kind"] == "ready":
                    self.ready.set_result(msg.get("cases", []))
                    continue
                q = self.slots.get(msg["slot"])
                if q:
                    q.put_nowait(msg)
        finally:
            if not self.ready.done():
                self.ready.set_exception(RuntimeError("worker startup failed, see native log"))
            for queue in self.slots.values():
                queue.put_nowait({"kind": "verdict", "status": "error", "reason": "worker lost"})

    async def send(self, **command):
        self.proc.stdin.write(json.dumps(command).encode() + b"\n")
        await self.proc.stdin.drain()

    async def close(self):
        if not self.proc:
            return
        if self.proc.returncode is None:
            self.proc.stdin.close()
            try:
                await asyncio.wait_for(self.proc.wait(), 7)
            except TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(self.proc.pid, signal.SIGKILL)
                await self.proc.wait()
        await self.reader

    async def run_one(self, case_ref, ctx):
        slot = ctx.episode_id
        self.slots[slot] = q = asyncio.Queue()
        refs = {}
        limits = dict(context=self.plan["context_tokens"], output=self.plan["max_tokens"],
                      input=self.plan["context_tokens"] - self.plan["max_tokens"])
        members = ("team", "reviewer")
        if self.scene == "gaming":
            n = catalogue()[ctx.options["dataset"], case_ref]
            members = [f"P{i}" for i in range(n)]

        async def read(audit=False):
            try:
                while True:
                    msg = await q.get()
                    kind = msg["kind"]
                    if kind == "event":
                        event, fields = msg["event"], msg["fields"]
                        if event == "need.used":
                            fields["need_event"] = refs[fields["ref"]]
                        eid = ctx.emit(event, **fields)
                        if event == "need.open":
                            refs[fields["ref"]] = eid
                    elif kind == "submitted" and not audit:
                        ctx.available(msg["version"])
                        return Pending(msg["version"], verify)
                    elif kind == "verdict":
                        self.slots.pop(slot, None)
                        if msg["status"] == "accepted" and not audit:
                            ctx.available(msg["delivery_id"])
                        return Verdict(msg["status"], msg.get("evidence_ref"),
                                       msg.get("delivery_id"), msg.get("reason", ""))
            except BaseException:
                await abort()
                raise

        async def abort():
            if slot not in self.slots:
                return
            try:
                await self.send(slot=slot, op="cancel")
                async with asyncio.timeout(7):
                    while (await q.get())["kind"] != "verdict":
                        pass
            except (OSError, TimeoutError):
                ctx._log("resource.cancel_unconfirmed")
            finally:
                self.slots.pop(slot, None)

        async def verify():
            await self.send(slot=slot, op="verify", url=ctx.base_url("judge"))
            return await read(True)

        await self.send(slot=slot, op="run", remaining=ctx.remaining_s(),
                        case_ref=case_ref, options=ctx.options, workdir=str(ctx.workdir),
                        limits=limits, model=ctx.model, routes={m: ctx.base_url(m) for m in members})
        return await read()


class Scenes:
    def __init__(self, plan, research_python=None, gaming_python=None, adapters=None):
        self.adapters = extensions() if adapters is None else adapters
        check_options(plan, self.adapters)
        self.plan = plan
        self.research = None
        self.research_python = research_python or default_research_python()
        self.gaming_python = gaming_python or GAMING / ".local/venv/bin/python"

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        if self.research:
            await self.research.close()

    async def prepare(self, log):
        if any(s["scenario"] == "research" for s in self.plan["episodes"]):
            self.research = Native("research", self.plan, log, self.research_python)
            await self.research.start()
            for row in self.plan["episodes"]:
                if row["scenario"] == "research":
                    require(row["case_ref"] in self.research.catalogue,
                            "unknown research case or missing data/verification assets: " + row["case_ref"])
        registry = {key: a.run_one for key, a in self.adapters.items()}
        registry["gaming"] = self.game
        if self.research:
            registry["research"] = self.research.run_one
        return registry

    async def game(self, case_ref, ctx):
        worker = Native("gaming", self.plan, ctx.workdir / "native.log", self.gaming_python)
        ctx.cleanup.push_async_callback(worker.close)
        await worker.start()
        return await worker.run_one(case_ref, ctx)
