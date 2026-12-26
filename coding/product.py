"""Open-ended MARBLE product briefs. Self-tests yield a trace for review, never a pass."""
import json
from hashlib import sha256
from otb.runner import Verdict
from .scene import Project, digest, isolated


class Product(Project):
    def prompt(self):
        return (self.case["commission"] +
                "\nUse the native task tool (general) to delegate development, testing or review. "
                "Share one solution.py via coding_read and coding_write. Use coding_test with a "
                "Python script containing top-level assertions against the solution module. "
                "The isolated environment has standard Python only. Revise and retest on failure. "
                "When ready, call coding_submit as lead. The product receives separate external review.")

    async def act(self, session, method, args):
        if method != "test" or self.version or not self.rev:
            return await super().act(session, method, args)
        tests = args.get("tests")
        if not isinstance(tests, str) or not 0 < len(tests.encode()) <= 32768:
            return dict(ok=False, reason="supply a test script under 32 KiB")
        result = await isolated(self.code, {"tests": tests})
        if result["ok"]:
            output = result.pop("output")
            result.update(ok=output.rstrip().endswith(b"checks-finished"),
                          log=output.decode(errors="replace")[-800:])
        self.result = result
        (self.ctx.workdir/"checks.py").write_text(tests, encoding="utf8")
        if not result["ok"] and not self.issue:
            self.issue = self.ctx.emit("need.open", trigger="failed_self_test", ref=str(self.rev))
        return dict(result, revision=self.rev)

    async def audit(self):
        record = dict(case_ref=self.case["key"], case_sha256=digest(self.case),
                      version=self.version, self_test=self.result,
                      test_sha256=sha256((self.ctx.workdir/"checks.py").read_bytes()).hexdigest(),
                      accepted=False)
        (self.ctx.workdir/"receipt.json").write_text(json.dumps(record), encoding="utf8")
        return Verdict("unverified", "receipt.json", self.version, "product brief requires independent review")
