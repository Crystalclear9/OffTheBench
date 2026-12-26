"""Extension contracts, evidence checks, and the native CLI over a local test responder."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aiohttp import web
from coding import scene
from otb.__main__ import check, run
from otb.gateway import StreamMeter
from otb.scenes import check_options, extensions, catalogue

ROOT = Path(__file__).resolve().parents[1]
LINUX = sys.platform == "linux"
PACK = [{"key": "extra/id-v1", "brief": "Return the input number.", "title": "Identity",
         "public": [[2, 2]], "hidden": [[4, 4], [8, 8]], "reference": "def solve(x): return x"}]


def plan(key="extra/id-v1", scenario="coding"):
    return dict(run_id="extra-test", mode="online", service_id="fixture", model="test", profile="check",
                timeout_s=40, clock_id="controller", episodes=[dict(episode_id="A", scenario=scenario,
                                                                   case_ref=key, at_s=0)])


class Extensions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.pack = self.dir / "pack.json"
        self.pack.write_text(json.dumps(PACK))
        env = patch.dict(os.environ, OTB_CODING_PACKS=str(self.pack))
        env.start()
        self.addCleanup(env.stop)
        self.out = self.dir / "batch"

    def test_catalogue_validation(self):
        check_options(plan())
        with self.assertRaises(ValueError):
            check_options(plan("unknown"))
        p = plan()
        p["episodes"][0]["options"] = {"client": "reference"}
        p["profile"] = "live"
        with self.assertRaises(ValueError):
            check_options(p)
        with self.assertRaises(ValueError):
            extensions(["coding.scene"])
        self.pack.write_text(json.dumps(PACK * 2))
        with self.assertRaises(ValueError):
            check_options(plan())

    def test_game_dataset_is_selected_and_pinned(self):
        first = (ROOT / "gaming/cases.jsonl").read_text().splitlines()[0]
        path = self.dir / "imported.jsonl"
        path.write_text(first)
        with patch.dict(os.environ, OTB_GAMING_PACKS=str(path)):
            p = plan("screeps/lab-3", "gaming")
            p["profile"] = "live"
            p["episodes"][0]["options"] = {"dataset": "imported"}
            check_options(p)
            self.assertEqual(catalogue()["imported","screeps/lab-3"], 4)
            path.write_text(first + "\n")
            with self.assertRaises(ValueError):
                check_options(p)

    def example(self):
        (self.dir / "example_adapter.py").write_text("""
from otb import Verdict
SCENARIO = 'fourth'
def cases(): return ['case/1']
def validate(key, opts, plan):
    if key not in cases(): raise ValueError('unknown')
async def run_one(key,ctx):
    (ctx.workdir/'done').write_text(key)
    ctx.available('v1')
    return Verdict('accepted','done','v1')
def verify(path, version, slot):
    return version=='v1' and path.read_text()==slot['case_ref']
""")

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", "-m", "otb", "--adapter", "example_adapter", *args],
                              cwd=ROOT, env=dict(os.environ, PYTHONPATH=str(self.dir)), check=True,
                              capture_output=True, text=True, timeout=120).stdout

    def test_extra_module_enters_cli_without_core_change(self):
        self.example()
        source = self.dir / "plan.json"
        source.write_text(json.dumps(plan("case/1", "fourth")))
        cli = self.cli
        self.assertIn("case/1", cli("list", "--scene", "fourth"))
        self.assertEqual(json.loads(cli("run",source,"--out",self.out))["online_total"]["accepted"], 1)
        self.assertEqual(json.loads(cli("analyze", self.out))["episodes"]["A"]["status"], "accepted")
        self.assertEqual(json.loads(cli("check", self.out))["episodes"], 1)
        with self.assertRaises(ValueError):
            check(self.out)

    @unittest.skipUnless(LINUX and (ROOT / "gaming/.local").is_dir() and
                         (ROOT / "research/assets/library/papers.sqlite").is_file(),
                         "requires staged Research and Gaming")
    def test_four_scenes_share_one_controller(self):
        self.example()
        mixed = plan("case/1","fourth")
        mixed.update(timeout_s=90, audit_timeout_s=90)
        for name, key in [("coding","extra/id-v1"),("gaming","screeps/lab-3"),("research","B02")]:
            mixed["episodes"].append(dict(scenario=name, case_ref=key, episode_id=name, at_s=0))
        source = self.dir / "mixed.json"
        source.write_text(json.dumps(mixed))
        result = json.loads(self.cli("run",source,"--out",self.out))
        self.assertEqual(result["outcomes_by_scene"], {k:{"accepted":1} for k in
                         ("coding","gaming","research","fourth")})
        self.assertEqual(json.loads(self.cli("check",self.out)),result)
        self.assertEqual(len(json.loads(self.cli("analyze",self.out))["episodes"]),4)

    def test_stream_id_is_not_ready_arguments(self):
        meter = StreamMeter()
        for ix, text in enumerate(['{"x":', '4}']):
            call = dict(index=0, function=dict(arguments=text))
            if not ix:
                call.update(id="T")
                call["function"].update(name="task")
            meter.feed(b"data: " + json.dumps(dict(choices=[dict(delta=dict(tool_calls=[call]))])).encode()+b"\n")
            self.assertEqual(meter.ready, [("T", 0, "task")] if ix else [])

    @unittest.skipUnless(LINUX, "requires Linux sandbox")
    async def test_add_pack_and_detect_changed_code(self):
        self.assertEqual((await run(plan(), self.out, None))["online_total"]["accepted"], 1)
        (self.out/"episodes/00000/solution.py").write_text("changed")
        with self.assertRaises(ValueError):
            check(self.out)

    @unittest.skipUnless(LINUX, "requires Linux sandbox")
    async def test_public_tests_alone_cannot_pass(self):
        self.pack.write_text(json.dumps([dict(PACK[0], reference="def solve(x): return 2")]))
        rep = await run(plan(), self.out, None)
        self.assertEqual(rep["outcomes_by_scene"]["coding"], {"rejected":1})

    @unittest.skipUnless(LINUX, "requires Linux sandbox")
    async def test_feedback_only_discloses_public_values(self):
        src = "def solve(x): return 3"
        pairs = [[2, 2]]
        result = await scene.evaluate(src, pairs, feedback=True)
        self.assertEqual(result["first_failure"], dict(index=0, given=2, expected=2, actual="3"))
        self.assertNotIn("first_failure", await scene.evaluate(src, pairs))

    @unittest.skipUnless(LINUX, "requires Linux sandbox")
    async def test_isolation(self):
        for expression in ["open(" + repr(str(self.pack)) + ").read()", "__import__('socket').socket()"]:
            res = await scene.evaluate("def solve(x): return "+expression, [[1, 1]])
            self.assertFalse(res["ok"])
            self.assertIn("PermissionError", res["reason"])

    @unittest.skipUnless(LINUX, "requires Linux sandbox")
    async def test_self_tests_are_not_a_delivery(self):
        from coding.product import Product
        from types import SimpleNamespace
        case = {"key": "marble-open/005"}
        ctx = SimpleNamespace(workdir=self.dir, emit=lambda *a, **k: 1, available=lambda v: None)
        job = Product(case,ctx)
        await job.dispatch("lead","write",dict(code="def add(a,b): return a+b"))
        ok = await job.dispatch("lead","test",dict(tests="assert solution.add(1,1) == 2"))
        self.assertTrue(ok["ok"], ok)
        await job.dispatch("lead","submit",{})
        self.assertTrue(job.version)
        self.assertEqual((await job.audit()).status, "unverified")

    @unittest.skipUnless(LINUX and (ROOT / "coding/node_modules/.bin/opencode").exists(), "requires native CLI")
    async def test_real_opencode_fix_and_submit(self):
        actions = [("coding_write", {"code":"def solve(x): return 0"}), ("coding_test", {}),
                   ("coding_write", {"base":1,"code":PACK[0]["reference"]}), ("coding_test", {}),
                   ("coding_submit", {})]
        used = []
        async def respond(req):
            data = await req.json()
            delta = {"role":"assistant","content":"Done"}
            reason = "stop"
            if data.get("tools") and actions:
                method, options = actions.pop(0)
                used.append(method)
                delta = dict(role="assistant", tool_calls=[
                    dict(index=0, id="c"+str(len(used)), type="function",
                         function=dict(name=method, arguments=json.dumps(options)))])
                reason = "tool_calls"
            body = "".join("data: " + json.dumps(dict(id="test",object="chat.completion.chunk",
                          created=161,model="test",choices=[dict(index=0,delta=d,finish_reason=r)]))+"\n\n"
                           for d,r in [(delta,None),({},reason)])
            return web.Response(text=body+"data: [DONE]\n\n",content_type="text/event-stream")
        app = web.Application()
        app.router.add_post("/v1/chat/completions", respond)
        server = web.AppRunner(app)
        await server.setup()
        self.addAsyncCleanup(server.cleanup)
        site = web.TCPSite(server,"127.0.0.1",0)
        await site.start()
        url = f"http://127.0.0.1:{server.addresses[0][1]}/v1"
        rep = await run(dict(plan(), profile="live", capture=True), self.out, url)
        stats = rep["online_total"]
        self.assertEqual((stats["accepted"],stats["needs"],stats["used"]),(1,1,1),
                         (used, rep["outcomes_by_scene"], (self.out/"episodes/00000/opencode.log").read_text()[-450:]))
