"""Versioned Coding cases. The model can only touch the current project's tools."""
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from otb.report import require
from otb.runner import Pending, Verdict
from .client import HERE, launch

SCENARIO = "coding"
MARBLE_HASH = "7189bb38cb1c099dfa42c55af9b56ad4d177df986ff0f357160928e9d401d48b"


BRIEFS_HASH = "19c222b4138d27ec50e5e1292b0159dc6b01ffbcddfb6a2771c8c0f5a556a9b1"


def digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()).hexdigest()


def cases():
    """Extra packs are supplied by the operator, never by a workload plan."""
    source = Path(os.getenv("OTB_MARBLE", HERE / "queries/marble.jsonl"))
    rows = {}
    if "OTB_MARBLE" in os.environ:
        require(source.is_file(), "missing configured MARBLE input")
    if source.is_file():
        data = source.read_bytes()
        require(sha256(data).hexdigest() in (MARBLE_HASH, BRIEFS_HASH), "unexpected MARBLE snapshot")
        for item in map(json.loads, data.decode().splitlines()):
            require(item["scenario"] == "coding" and item["task_id"] not in rows, "invalid MARBLE row")
            rows[item["task_id"]] = item["task"]["content"]
        require(len(rows) == 100, "incomplete MARBLE source")
    files = [HERE / "contracts.json"] if rows else []
    files += [Path(p) for p in os.getenv("OTB_CODING_PACKS", "").split(os.pathsep) if p]
    from .release import releases
    index = releases()
    # Full product briefs have no independent oracle in the shared snapshot.
    for n, text in rows.items():
        key = f"marble-open/{n:03d}"
        index[key] = dict(key=key, source=n, commission=text, source_sha256=MARBLE_HASH)
    for file in files:
        for item in json.loads(file.read_text(encoding="utf8")):
            key = item["key"]
            require(isinstance(key, str) and key and not key.startswith(("release/", "marble-open/")) and key not in index, "duplicate or empty Coding ID")
            for name in ("public", "hidden"):
                tests = item.get(name)
                require(isinstance(tests, list) and tests and all(
                    isinstance(x, list) and len(x) == 2 for x in tests), f"invalid {key}/{name}")
            require(all(isinstance(item.get(k), str) and item[k].strip()
                        for k in ("title", "brief", "reference")), "incomplete Coding contract")
            if "source" in item:
                original = rows.get(item["source"], "")
                require(item["title"] in original, "source/task mismatch")
                item["commission"] = original
            index[key] = item
    return index


def validate(key, opts, plan):
    require(set(opts) <= {"client", "context_tokens", "max_tokens", "case_sha256"}, "unknown Coding option")
    case = cases().get(key)
    require(case is not None, f"unknown Coding case {key}, check OTB_MARBLE or OTB_CODING_PACKS")
    if key.startswith("marble-open/"):
        require(plan.get("profile", "live") == "live", "open briefs require a real client and external review")
    fields = dict(client="reference" if plan.get("profile") == "check" else "opencode",
                  case_sha256=digest(case), context_tokens=plan["context_tokens"], max_tokens=plan["max_tokens"])
    for name, expected in fields.items():
        require(opts.setdefault(name, expected) == expected, f"Coding {name} mismatch")


async def isolated(source, inputs):
    """Send only inputs into the sandbox. Keep the answer key in this process."""
    with TemporaryDirectory(dir=os.getenv("OTB_TMPDIR"), prefix="ci-") as tmp:
        root = Path(tmp)
        scratch = root / "scratch"
        scratch.mkdir()
        (root/"solution.py").write_text(source, encoding="utf8")
        with (root/"out").open("wb") as out, (root/"err").open("wb") as err:
            proc = await asyncio.create_subprocess_exec(
                sys.executable, "-BI", str(HERE / "judge.py"), cwd=root,
                env=dict(HOME=tmp, TMPDIR=str(scratch), LANG="C.UTF-8"),
                stdin=-1, stdout=out, stderr=err)
            try:
                await asyncio.wait_for(proc.communicate(json.dumps(inputs).encode()), 7)
            except TimeoutError:
                return dict(ok=False, reason="execution timeout")
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        data = (root/"out").read_bytes()
        if not data.startswith(b"sandbox-ready\n"):
            raise RuntimeError("sandbox initialization failed")
        if proc.returncode:
            return dict(ok=False, reason=(root/"err").read_bytes().decode(errors="replace")[-380:]
                        or "execution failed")
        return dict(ok=True, output=data.split(b"\n", 1)[1])


async def evaluate(source, pairs, *, feedback=False):
    result = await isolated(source, [x for x, _ in pairs])
    if not result["ok"]:
        return result
    try:
        answers = json.loads(result["output"])
        if type(answers) is not list or len(answers) != len(pairs):
            raise ValueError
        wrong = [i for i, (ans, (_, want)) in enumerate(zip(answers, pairs)) if digest(ans) != digest(want)]
        result = dict(ok=not wrong, failed=wrong, total=len(pairs))
        if feedback and wrong:
            i = wrong[0]
            result["first_failure"] = dict(index=i, given=pairs[i][0], expected=pairs[i][1],
                                           actual=json.dumps(answers[i], ensure_ascii=False)[:600])
        return result
    except (ValueError, RecursionError, UnicodeError):
        return dict(ok=False, reason="return JSON values and do not print")


class Project:
    def __init__(self, case, ctx):
        self.case, self.ctx = case, ctx
        self.members = set()
        self.lead = self.version = self.fault = self.issue = None
        self.rev, self.code, self.result = 0, "", {}
        self.lock = asyncio.Lock()

    async def dispatch(self, session, method, args, call=None, turn_id=None):
        if session not in self.members:
            self.members.add(session)
            self.lead = self.lead or session
            self.ctx.emit("member.join", member=session, role=args.get("agent"))
        if method == "turn":
            return {}
        if method in ("delegate.start", "delegate.end"):
            self.ctx.emit(method, member=session, turn_id=turn_id, call=call, task_id=args.get("task_id"))
            return {}
        cid = uuid4().hex
        self.ctx.emit("tool.start", name=method, call_id=cid, member=session)
        outcome = "error"
        try:
            async with self.lock:
                result = await self.act(session, method, args)
                outcome = "ok" if result.get("ok", True) else "failed"
                return result
        finally:
            self.ctx.emit("tool.end", call_id=cid, name=method, member=session, status=outcome, revision=self.rev)

    async def act(self, session, method, args):
        if method == "read":
            return dict(code=self.code, revision=self.rev, latest_test=self.result)
        if self.version:
            return dict(ok=False, reason="already submitted")
        if method == "write":
            code = args.get("code")
            if type(code) is not str or not 0 < len(code.encode()) <= 65536:
                return dict(ok=False, reason="expected Python source under 64 KiB")
            if args.get("base", 0) != self.rev:
                return dict(ok=False, reason="Read latest revision with coding_read, then write with base=revision")
            if code != self.code:
                self.rev += 1
                self.code, self.result = code, {}
                (self.ctx.workdir/"solution.py").write_text(code, encoding="utf8", newline="\n")
            return dict(revision=self.rev, next="coding_test")
        if method == "test" and self.rev:
            self.result = await evaluate(self.code, self.case["public"], feedback=True)
            if not self.result["ok"] and not self.issue:
                self.issue = self.ctx.emit("need.open", trigger="failed_public_ci", ref=str(self.rev))
            return dict(self.result, revision=self.rev)
        if method == "submit" and session == self.lead and self.result.get("ok"):
            if self.issue:
                self.ctx.emit("need.used", need_event=self.issue, revision=self.rev)
            self.version = sha256(self.code.encode()).hexdigest()
            self.ctx.available(self.version)
            return dict(version=self.version, submitted=True)
        return dict(ok=False, reason="Write code, test it, then the lead must submit a passing revision.")

    async def reference(self):
        await self.dispatch("control", "write", {"code": self.case["reference"]})
        await self.dispatch("control", "test", {})
        await self.dispatch("control", "submit", {})

    def prompt(self):
        case = self.case
        return (
            "You lead a coding team. Delegate the implementation with task (subagent_type=general). "
            "Give the developer the exact API below and tell them to use coding_write. "
            "Inspect their shared file via coding_read. You can write or fix it yourself. "
            "Run coding_test. If it fails, fix the current revision and retest. "
            "Call coding_submit as lead when tests pass, then finish. No shell or network.\n"
            "Background product brief (only the specified milestone is in scope):\n"
            + case.get("commission", "") + "\nCurrent delivery ONLY: implement solution.py, "
            "function solve(x), standard Python only, no printing. " + case["brief"]
            + "\nPublic [input, expected] examples: " + json.dumps(case["public"], ensure_ascii=False))

    async def audit(self):
        path = self.ctx.workdir/"solution.py"
        if sha256(path.read_bytes()).hexdigest() != self.version:
            return Verdict("unverified", reason="submission changed")
        tests = self.case["public"] + self.case["hidden"]
        result = await evaluate(self.code, tests)
        receipt = dict(version=self.version, case_ref=self.case["key"], case_sha256=digest(self.case),
                       revision=self.rev, accepted=result["ok"], tests=len(tests), result=result)
        (self.ctx.workdir/"receipt.json").write_text(json.dumps(receipt), encoding="utf8")
        return Verdict("accepted" if result["ok"] else "rejected", "receipt.json", self.version,
                       "" if result["ok"] else "independent CI failed")


def verify(path, version, slot):
    if slot["case_ref"].startswith("marble-open/"):
        return False
    if slot["case_ref"].startswith("release/"):
        from .release import verify as verify_release
        return verify_release(path, version, slot)
    receipt = json.loads(path.read_text(encoding="utf8"))
    code = path.parent / "solution.py"
    return (not code.is_symlink() and sha256(code.read_bytes()).hexdigest() == version == receipt["version"]
            and receipt["accepted"] is True and receipt["case_ref"] == slot["case_ref"]
            and receipt["case_sha256"] == slot["options"]["case_sha256"]
            and receipt["result"]["ok"] is True and receipt["result"]["failed"] == []
            and receipt["result"]["total"] == receipt["tests"] >= 2)


async def run_one(case_ref, ctx):
    case = cases()[case_ref]
    require(digest(case) == ctx.options["case_sha256"], "case changed after validation")
    if case_ref.startswith("release/"):
        from .release import Release
        project = Release(case, ctx)
    elif case_ref.startswith("marble-open/"):
        from .product import Product
        project = Product(case, ctx)
    else:
        project = Project(case, ctx)
    if ctx.options["client"] == "reference":
        await project.reference()
    else:
        prompt = project.prompt()
        rc = await launch(ctx, project, prompt)
        if rc and ctx.request_limit_hit and not project.version:
            return Verdict("incomplete", reason="request budget reached before submission")
        if rc or project.fault:
            return Verdict("error", reason=f"OpenCode exit {rc}, tools {project.fault}")
    if not project.version:
        return Verdict("incomplete", reason="no tested submission")
    return Pending(project.version, project.audit)
