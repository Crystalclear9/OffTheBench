"""Extension contracts, evidence checks, and the native CLI over a local test responder."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from otb.__main__ import check
from otb.gateway import StreamMeter
from otb.scenes import check_options, extensions, catalogue

ROOT = Path(__file__).resolve().parents[1]
LINUX = sys.platform == "linux"


def plan(key, scenario):
    return dict(run_id="extra-test", mode="online", service_id="fixture", model="test", profile="check",
                timeout_s=40, clock_id="controller", episodes=[dict(episode_id="A", scenario=scenario,
                                                                   case_ref=key, at_s=0)])


class Extensions(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.getenv("OTB_TMPDIR"))
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.out = self.dir / "batch"

    def test_only_explicit_adapters_are_loaded(self):
        self.assertEqual(extensions(), {})
        with self.assertRaisesRegex(ValueError, "unsupported scene"):
            check_options(plan("case/1", "unregistered"))

    def test_game_dataset_is_selected_and_pinned(self):
        first = (ROOT / "gaming/queries/cases.jsonl").read_text().splitlines()[0]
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

    def test_reject_invalid_game_packs_before_starting_workers(self):
        path = self.dir / "bad.jsonl"
        original = json.loads((ROOT / "gaming/queries/cases.jsonl").read_text().splitlines()[0])
        broken = [
            dict(players=True), dict(game="missing"), dict(goal=" "),
            dict(initial=dict(original["initial"], owners=["P0"])),
            dict(initial=dict(original["initial"], ticks=-1)),
            dict(check={"orders":0}), dict(check={"orders":4})]
        with patch.dict(os.environ, OTB_GAMING_PACKS=str(path)):
            for update in broken:
                path.write_text(json.dumps(dict(original,**update)))
                with self.subTest(update=update), self.assertRaises(ValueError):
                    catalogue()

    def test_plan_cannot_change_model_mode_or_source(self):
        for scope, options in [("research",{"show_input_schema":True}),
                               ("research",{"client":"team"}),
                               ("gaming",{"client":"opencode"}),
                               ("gaming",{"dataset":"../unknown"})]:
            p = plan("A01" if scope == "research" else "screeps/lab-3",scope)
            p["episodes"][0]["options"] = options
            with self.subTest(scope=scope,opts=options),self.assertRaises(ValueError):
                check_options(p)

    def example(self):
        (self.dir / "example_adapter.py").write_text("""
from otb import Verdict
SCENARIO = 'example'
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
        source.write_text(json.dumps(plan("case/1", "example")))
        cli = self.cli
        self.assertIn("case/1", cli("list", "--scene", "example"))
        self.assertEqual(json.loads(cli("run",source,"--out",self.out))["online_total"]["accepted"], 1)
        self.assertEqual(json.loads(cli("analyze", self.out))["episodes"]["A"]["status"], "accepted")
        self.assertEqual(json.loads(cli("check", self.out))["episodes"], 1)
        with self.assertRaises(ValueError):
            check(self.out)

    @unittest.skipUnless(LINUX and (ROOT / "gaming/.local").is_dir() and
                         (ROOT / "research/assets/library/papers.sqlite").is_file(),
                         "requires staged Research and Gaming")
    def test_extension_can_share_the_controller(self):
        self.example()
        mixed = plan("case/1","example")
        mixed.update(timeout_s=90, audit_timeout_s=90)
        for name, key in [("gaming","screeps/lab-3"),("research","B02")]:
            mixed["episodes"].append(dict(scenario=name, case_ref=key, episode_id=name, at_s=0))
        source = self.dir / "mixed.json"
        source.write_text(json.dumps(mixed))
        result = json.loads(self.cli("run",source,"--out",self.out))
        self.assertEqual(result["outcomes_by_scene"], {k:{"accepted":1} for k in
                         ("gaming","research","example")})
        self.assertEqual(json.loads(self.cli("check",self.out)),result)
        self.assertEqual(len(json.loads(self.cli("analyze",self.out))["episodes"]),3)

    def test_stream_id_is_not_ready_arguments(self):
        meter = StreamMeter()
        for ix, text in enumerate(['{"x":', '4}']):
            call = dict(index=0, function=dict(arguments=text))
            if not ix:
                call.update(id="T")
                call["function"].update(name="task")
            meter.feed(b"data: " + json.dumps(dict(choices=[dict(delta=dict(tool_calls=[call]))])).encode()+b"\n")
            self.assertEqual(meter.ready, [("T", 0, "task")] if ix else [])
