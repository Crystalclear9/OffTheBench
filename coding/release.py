"""Joint release for a pinned Click tree and two independent CooperBench suites."""
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
from uuid import uuid4

from .scene import Project, digest
from .client import HERE
from otb.report import require
from otb.runner import Verdict

COMPATIBILITY = '    ctx_args = {k: v for k, v in ctx_args.items() if k != "on_exit"}\n'
BASE = "d8763b93021c416549b5f8b4b5497234619410db"
HASHES = {
    "base.tgz": "9896efeaf4f65b2df80ad194606498c40d6ee029a98ba4fdbd684c1c3bdd61d5",
    "1-feature.md": "dfe8289f9ecf94afa48e111ac6d1e21f53f0d2abd4f722df001df6be37139eb4",
    "1-feature.patch": "7be1f0107baf925d7d105dabd519ebd96d629da47dc4489b39e3c75b4bdb848a",
    "1-tests.patch": "685d8cb338cd0d64bfbde4a0de63f665f84c81ba8d9656a215d2c6b1ed519f8c",
    "2-feature.md": "ff83f7af30b660e22217519ee2a872e358bc10d6f661ea9701f6d11e3a3daf67",
    "2-feature.patch": "212b1f22655428653b7314d1227dc939c76d3c8bc35ee14440f7f4b8fc4571f8",
    "2-tests.patch": "03015d17fe6c5d58cab5b2cf058c0e5ac159e18b58045f956eaff866496246a8",
}
VERIFIER = HERE / "click_verifier.py"


def source():
    return Path(os.getenv("OTB_CLICK2800", HERE / "sources/click2800")).resolve()


def releases():
    root = source()
    if not root.exists():
        return {}
    for name, want in HASHES.items():
        require(sha256((root / name).read_bytes()).hexdigest() == want, "changed Click input " + name)
    return {key: dict(key=key, patches=features, base=BASE, inputs=HASHES,
                      adjustment=COMPATIBILITY if key.endswith("-compat") else "",
                      verifier=sha256(VERIFIER.read_bytes()).hexdigest())
            for key, features in [("release/click2800-1-2", [1, 2]),
                                  ("release/click2800-1-2-partial", [1]),
                                  ("release/click2800-1-2-compat", [1, 2])]}


async def execute(view, *cmd):
    proc = await asyncio.create_subprocess_exec(
        *map(str, cmd), cwd=view, stdin=-3, stdout=-1, stderr=-2,
        env=dict(HOME=str(view/"scratch"), TMPDIR=str(view/"scratch"), LANG="C.UTF-8",
                 PATH="/usr/bin:/bin", GIT_CONFIG_NOSYSTEM="1"))
    try:
        data, _ = await asyncio.wait_for(proc.communicate(), 35)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    return proc.returncode, data.decode(errors="replace")


def extract(view):
    with tarfile.open(source()/"base.tgz") as archive:
        for item in archive:
            filename = item.name.removeprefix("click-" + BASE + "/")
            if not item.isfile() or not (filename.startswith(("src/click/", "tests/")) or filename == "pyproject.toml"):
                continue
            file = view / filename
            require(file.resolve().is_relative_to(view), "out of tree Click input")
            file.parent.mkdir(exist_ok=True, parents=True)
            file.write_bytes(archive.extractfile(item).read())


async def suite(case, feature, out):
    with tempfile.TemporaryDirectory(prefix="git-", dir=os.getenv("OTB_TMPDIR")) as directory:
        view = Path(directory).resolve()
        (view/"scratch").mkdir()
        await asyncio.to_thread(extract, view)
        patches = [f"{i}-feature.patch" for i in case["patches"]] + [f"{feature}-tests.patch"]
        for patch in patches:
            code, text = await execute(view, "git", "apply", "--ignore-whitespace", source()/patch)
            require(code == 0, "failed to apply " + patch)
        if case["adjustment"]:
            # Third candidate variant. Modify product code only, never the test suite.
            module = view / "src/click/shell_completion.py"
            text = module.read_text(encoding="utf8")
            anchor = "    with cli.make_context(prog_name, args.copy(), **ctx_args) as ctx:"
            require(text.count(anchor) == 1, "unexpected completion source")
            module.write_text(text.replace(anchor, case["adjustment"] + anchor), encoding="utf8")
        tree = digest({p.relative_to(view).as_posix(): sha256(p.read_bytes()).hexdigest()
                       for p in sorted((view/"src").rglob("*")) if p.is_file()})
        code, text = await execute(view, os.environ.get("OTB_PYTEST_PYTHON", "/usr/bin/python3"), "-BI", VERIFIER, view, view / "scratch")
        out.write_text(text, encoding="utf8")
        tail = text.strip().splitlines()[-1] if text.strip() else ""
        counts = {k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|errors?)\b", tail)}
        require(code in (0, 1) and counts.get("passed") and not any(k.startswith("error") for k in counts)
                and (code == 0 or counts.get("failed")), "inconclusive pytest execution")
        return dict(feature=feature, tree=tree, ok=code == 0, counts=counts,
                    log=out.name, log_sha256=sha256(out.read_bytes()).hexdigest())


def decision(results):
    require(len(results) == 2 and {r["feature"] for r in results} == {1, 2}
            and len({r["tree"] for r in results}) == 1, "inconsistent candidate or missing suite")
    return "ship" if all(r["ok"] for r in results) else "hold"


class Release(Project):
    def __init__(self, case, ctx):
        super().__init__(case, ctx)
        self.gates = {n: asyncio.Lock() for n in (1, 2)}
        self.observed = {}
        self.issues = {}
        self.payload = None

    async def dispatch(self, session, method, args, call=None, turn_id=None):
        if method != "ci":
            return await super().dispatch(session, method, args, call, turn_id)
        n = args.get("feature")
        if type(n) is not int or n not in self.gates or self.version:
            return dict(ok=False, reason="expected one active feature, 1 or 2")
        async with self.gates[n]:
            if n in self.observed:
                return self.observed[n]
            cid = uuid4().hex
            self.ctx.emit("tool.start", name="ci", call_id=cid, member=session, feature=n)
            try:
                report = await suite(self.case, n, self.ctx.workdir / f"ci-{n}.log")
            except BaseException:
                self.ctx.emit("tool.end", name="ci", call_id=cid, member=session, status="error")
                raise
            self.observed[n] = report
            self.ctx.emit("tool.end", name="ci", call_id=cid, member=session, ok=report["ok"],
                          feature=n, tree=report["tree"], counts=report["counts"])
            if not report["ok"]:
                self.issues[n] = self.ctx.emit("need.open", trigger="failed_release_ci", ref=str(n))
            return report

    async def act(self, session, method, args):
        if method == "read":
            return dict(reports=self.observed, base=BASE)
        if method != "submit" or self.version or session != self.lead or len(self.observed) != 2:
            return dict(ok=False, reason="Lead submits one decision only after both CI results are ready.")
        choice = args.get("decision")
        if choice not in ("ship", "hold"):
            return dict(ok=False, reason="expected ship or hold")
        dossier = dict(decision=choice, results=[self.observed[n] for n in (1, 2)],
                       case_sha256=digest(self.case))
        self.payload = json.dumps(dossier, sort_keys=True).encode()
        (self.ctx.workdir / "decision.json").write_bytes(self.payload)
        self.version = sha256(self.payload).hexdigest()
        for n, issue in self.issues.items():
            self.ctx.emit("need.used", need_event=issue, feature=n)
        self.ctx.available(self.version)
        return dict(submitted=True, version=self.version)

    async def audit(self):
        actual = json.loads(self.payload)
        require(digest(releases()[self.case["key"]]) == digest(self.case), "release inputs changed")
        independent = [await suite(self.case, n, self.ctx.workdir/f"audit-{n}.log") for n in (1, 2)]
        require(equivalent(actual["results"], independent), "CI results did not reproduce")
        good = actual["decision"] == decision(independent)
        receipt = dict(version=self.version, case_ref=self.case["key"], case_sha256=digest(self.case),
                       accepted=good, results=independent)
        (self.ctx.workdir/"receipt.json").write_text(json.dumps(receipt), encoding="utf8")
        return Verdict("accepted" if good else "rejected", "receipt.json", self.version,
                       "" if good else "release decision disagrees with CI")

    async def reference(self):
        await self.dispatch("control", "turn", {})
        both = await asyncio.gather(*(self.dispatch(f"ci-{n}", "ci", {"feature":n}) for n in (1, 2)))
        await self.dispatch("control", "submit", dict(decision=decision(both)))

    def prompt(self):
        briefs = "\n".join((source()/f"{i}-feature.md").read_text()[:650] for i in (1,2))
        return ("You are responsible for releasing a candidate Click build. Decide whether BOTH "
                "features work. Delegate each feature to a general subagent via task; ask each to "
                "run coding_ci(feature=1 or 2) for its own feature. The candidate is the same. "
                "Use coding_read to inspect both reports and coding_ci yourself for any missing tests. "
                "Use coding_submit with decision ship only if both CI suites pass, otherwise hold. "
                "Do not edit code. Finish immediately after submission.\n" + briefs)


def equivalent(left, right):
    keys = ("feature", "tree", "counts", "ok")
    return len(left) == len(right) == 2 and all(
        a[k] == b[k] for a, b in zip(left, right) for k in keys)


def verify(path, version, slot):
    receipt = json.loads(path.read_text(encoding="utf8"))
    file = path.parent / "decision.json"
    if file.is_symlink() or sha256(file.read_bytes()).hexdigest() != version:
        return False
    d = json.loads(file.read_bytes())
    for prefix, reports in [("ci", d["results"]), ("audit", receipt["results"])]:
        for row in reports:
            log = path.parent / f"{prefix}-{row['feature']}.log"
            if log.name != row["log"] or log.is_symlink() or sha256(log.read_bytes()).hexdigest() != row["log_sha256"]:
                return False
    return (receipt["version"] == version and receipt["accepted"] is True
            and receipt["case_ref"] == slot["case_ref"]
            and d["case_sha256"] == slot["options"]["case_sha256"] == receipt["case_sha256"]
            and equivalent(d["results"],receipt["results"]) and decision(receipt["results"]) == d["decision"])
