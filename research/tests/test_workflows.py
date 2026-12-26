"""Exercise the actual agent loop and the signed data path without a model service."""

import asyncio
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from runtime.adapter import ChatCompletions, JsonAgent
from runtime.assessment import bind_document, check, data_controls, packet, probes, record, replay
from runtime.library import Library
from runtime.project import Project
from runtime.sandbox import Pool
from runtime.team import Team
from queries import CASES
from queries.base import ResearchTask

EXPORT = """
import json,os
with open(os.environ['OTB_DATA']) as f:
    n=sum(1 for line in f)-1
with open(os.environ['OTB_OUTPUT'],'w') as out:
    json.dump({"rows":n},out)
print(json.dumps({"metrics":{"n":n},"export":"json"}))
"""
DERIVE = """
import json
path=json.load(open("artifacts.json"))["table"]
n=json.load(open(path))["rows"]
try:
    open(path,'w')
except PermissionError:
    pass
else:
    raise AssertionError("upstream is writable")
print(json.dumps({"metrics":{"ratio":n/90000}}))
"""


class Workflow(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library()

    def setUp(self):
        self.p = Project("A01", self.library, Pool())
        self.addCleanup(shutil.rmtree, self.p.run)
        self.addCleanup(self.p.close)

    async def test_multiple_files_replay_and_tamper(self):
        # Keep the large export test above 2 MiB regardless of the default scale.
        p = Project("A01", self.library, Pool(), full_data=True)
        self.addCleanup(shutil.rmtree, p.run)
        self.addCleanup(p.close)
        script = """
import os, shutil, json
from pathlib import Path
out = Path(os.environ["OTB_OUTPUT"])
out.mkdir()
shutil.copyfile(os.environ["OTB_DATA"], out / "rows.csv")
(out / "state.json").write_text(json.dumps({"state": "CA"}))
report({"n": sum(1 for _ in open(out / "rows.csv"))-1, "best_state": "CA"}, export="files")
"""
        rec = await p.experiment("lead", "data", script)
        self.assertEqual(rec["status"], "completed", rec)
        self.assertGreater(rec["export"]["size"], 2 << 20)
        self.assertEqual(rec["labels"], {"best_state": "CA"})
        self.assertTrue(p.evidence.verify(rec["receipt_id"]))
        downstream = """
import json
files = json.load(open("artifacts.json"))["data"]
report({"n": sum(1 for _ in open(files["rows.csv"])) - 1,
        "state": json.load(open(files["state.json"]))["state"]})
"""
        out = await p.experiment("lead", "verify", downstream, ["data"])
        self.assertEqual(out["metrics"], rec["metrics"])
        self.assertEqual(out["input_files"]["data"], rec["export"]["sha256"])
        reruns = await replay(p, p.evidence.nodes)
        self.assertTrue(all(item["reproduced"] for item in reruns.values()))
        (p.run / rec["receipt_id"] / "artifact.files/state.json").write_text("{}")
        self.assertFalse(p.evidence.verify(rec["receipt_id"]))
        with self.assertRaisesRegex(ValueError, "Artifact changed"):
            p.evidence.exports(["data"])
        (p.run / rec["receipt_id"] / "artifact.files/state.json").unlink()
        self.assertFalse(p.evidence.verify(rec["receipt_id"]))

    async def test_named_exports_and_table_replay(self):
        p = self.p
        script = """
import os, pandas as pd
from pathlib import Path
out = Path(os.environ["OTB_OUTPUT_DIR"])
assert out.is_dir() and not any(out.iterdir())
(out / "units.json").write_text('{"unit":"mV"}')
report({"n": 2}, table=pd.DataFrame({"x": [1, 2]}))
"""
        rec = await p.experiment("lead", "mixed", script)
        self.assertEqual(rec["status"], "completed", rec)
        self.assertEqual(set(rec["export"]["files"]), {"table.csv", "units.json"})
        check = """
import json
files = json.load(open("artifacts.json"))["mixed"]
assert artifacts["mixed"] == files
assert json.load(open(files["units.json"]))["unit"] == "mV"
report({"n": len(open(files["table.csv"]).readlines()) - 1})
"""
        child = await p.experiment("lead", "read", check, ["mixed"])
        self.assertEqual(child["metrics"], {"n": 2})
        results = await replay(p, p.evidence.nodes)
        self.assertTrue(all(r["reproduced"] for r in results.values()), results)

    async def test_reuse_named_tables_in_fresh_sandbox(self):
        p = self.p
        team = Team(p, None)
        script = """
import os, pandas as pd
assert not artifacts
rows = pd.read_csv(os.environ["OTB_DATA"])
groups = rows.groupby("STATE")[["AGEP"]].mean()
report({"n": len(rows)}, tables={"groups": groups, "rows.csv": rows})
"""
        view = await team.experiment("lead", "by/state", script=script)
        self.assertEqual(set(view["export"]["files"]), {"groups.csv", "rows.csv"})
        source = await team.act("lead", "artifact", dict(name=view["receipt"], source=True))
        self.assertEqual(source["reuse"], view["reuse"])
        read = f"""
import pandas as pd
groups = pd.read_csv({view["reuse"]["path"]})
rows = pd.read_csv(artifacts["by/state"]["rows.csv"])
assert set(groups.STATE) == set(rows.STATE)
report({{"n": len(rows)}})
"""
        child = await p.experiment("lead", "derived", read, view["reuse"]["inputs"])
        self.assertEqual(child["metrics"], view["metrics"])
        self.assertEqual(child["input_files"], {"by/state": view["export"]["sha256"]})
        empty = p.run / "empty.csv"
        empty.touch()
        self.assertEqual(await data_controls(p, p.evidence.nodes, empty), [])
        results = await replay(p, p.evidence.nodes)
        self.assertTrue(all(r["reproduced"] for r in results.values()), results)

    async def test_reuse_only_declared_exports(self):
        team = Team(self.p, None)
        view = await team.experiment("lead", "prior", script=EXPORT)
        example = view["reuse"]
        read = f'import json\nreport({{"n": json.load(open({example["path"]}))["rows"]}})'
        child = await team.experiment("lead", "derived", script=read, inputs=example["inputs"])
        self.assertEqual(child["metrics"], view["metrics"])
        self.assertNotIn("reuse", child)
        missing = await team.experiment("lead", "undeclared", script=read, inputs=["derived"])
        self.assertIn("KeyError", missing["stderr"])

    async def test_infer_directory_export_and_preserve_single_file(self):
        p = self.p
        for name, script in [
            ("named", 'out = Path(os.environ["OTB_OUTPUT_DIR"])'),
            ("legacy", 'out = Path(os.environ["OTB_OUTPUT"])\nout.mkdir()'),
        ]:
            code = "import os\nfrom pathlib import Path\n" + script + """
(out / "a.json").write_text('{}')
report({"n": 1})
"""
            rec = await p.experiment("lead", name, code)
            self.assertEqual(rec["export"]["format"], "files")
            self.assertEqual(p.evidence.exports([name])[name], {"a.json": b"{}"})
        for key in ("OTB_OUTPUT_FILE", "OTB_OUTPUT"):
            rec = await p.experiment("lead", key, EXPORT.replace("OTB_OUTPUT", key))
            self.assertEqual(rec["export"]["format"], "json")
        results = await replay(p, p.evidence.nodes)
        self.assertTrue(all(r["reproduced"] for r in results.values()), results)

    async def test_export_keeps_nondefault_row_identifiers(self):
        p = self.p
        script = """
import pandas as pd
data = pd.DataFrame({"rate":[0.1, 0.2]})
states = data.set_axis(["CA", "TX"])
report({"n":2}, tables={"plain":data, "states":states, "shift":data.set_axis(pd.RangeIndex(5,7)),
                        "named":data.rename_axis("row"), "multi":data.set_axis(pd.MultiIndex.from_tuples(
                            [("CA", 1), ("TX", 2)]))})
"""
        rec = await p.experiment("lead", "indexed", script)
        self.assertEqual(rec["status"], "completed", rec)
        files = p.evidence.exports(["indexed"])["indexed"]
        self.assertEqual(files["plain.csv"], b"rate\n0.1\n0.2\n")
        self.assertIn(b"CA,0.1\nTX,0.2", files["states.csv"])
        self.assertIn(b"5,0.1\n6,0.2", files["shift.csv"])
        self.assertIn(b"row,rate\n0,0.1", files["named.csv"])
        self.assertIn(b"CA,1,0.1", files["multi.csv"])

    async def test_parquet_footer_and_json_constants(self):
        from runtime.evidence import export_info

        p = self.p
        script = """
import os, pandas as pd
pd.DataFrame({"n":[1,2]}).to_parquet(os.environ["OTB_OUTPUT_FILE"])
report({"n":2}, export="parquet")
"""
        rec = await p.experiment("lead", "parquet", script)
        self.assertEqual(rec["status"], "completed", rec)
        data = p.evidence.exports(["parquet"])["parquet"]
        self.assertEqual(export_info(data, "parquet"), rec["export"])
        for broken in (b"PAR1PAR1", b"BAD!" + data[4:], data[:-6] + b"PAR1"):
            with self.assertRaisesRegex(ValueError, "parquet"):
                export_info(broken, "parquet")
        for token in (b"NaN", b"Infinity", b"-Infinity"):
            with self.assertRaisesRegex(ValueError, "JSON constant"):
                export_info({"nested.json": b'{"values":[' + token + b']}'}, "files")
        self.assertEqual(export_info(b'{"text":"NaN"}', "json")["format"], "json")

    async def test_export_conflicts_and_errors(self):
        team = Team(self.p, None)
        prefix = """
import os
from pathlib import Path
out = Path(os.environ["OTB_OUTPUT_DIR"])
single = Path(os.environ["OTB_OUTPUT_FILE"])
"""
        for i, (script, message) in enumerate([
            ('report([1, 2])', 'metrics dict'),
            ('report({"n": 1})\nreport({"n": 2})', 'Call report once'),
            ('report({"n": 1}, tables={})', 'nonempty'),
            ('report({"n": 1}, tables={"../x": None})', 'plain table names'),
            ('report({"n": 1}, tables={"x": None, "x.csv": None})', 'Duplicate table filename'),
            ('report({"n": 1}, table=[], tables={"x": None})', 'either'),
            ('(out / "x.csv").write_text("x")\nreport({"n": 1}, tables={"x": None})', 'overwrite'),
            ('(out / "a.json").write_text("{}")\nprint("log")', 'Call report'),
            ('(out / "a.json").write_text("{}")\nreport({"n": 1}, export="json")', 'OTB_OUTPUT_DIR'),
            ('(out / "a.parquet").write_bytes(b"PAR1PAR1")\nreport({"n":1})', 'parquet'),
            ('single.write_text("[NaN]")\nreport({"n":1}, export="json")', 'JSON constant'),
            ('(out / "bad.exe").write_text("x")\nreport({"n": 1})', 'filename'),
            ('(out / "bad.csv").write_text("a,b\\n1")\nreport({"n": 1})', 'CSV shape'),
            ('(out / "extra").mkdir()\nreport({"n": 1})', 'flat directory'),
            ('(out / "a.json").write_text("{}")\nsingle.write_text("{}")\nreport({"n": 1})', 'either'),
            ('import pandas as pd\n(out / "table.csv").write_text("x")\nreport({"n": 1}, table=pd.DataFrame())', 'overwrite'),
        ]):
            with self.subTest(script=script):
                name = f"bad{i}"
                view = await team.experiment("lead", name, script=prefix + script)
                self.assertIn(message, view.get("error") or view["stderr"])
                self.assertNotIn(name, self.p.artifacts("lead"))

    async def test_experiment_count(self):
        for i in range(13):
            rec = await self.p.experiment(
                "lead", f"trial{i}", 'print(\'{"metrics":{"n":1}}\')'
            )
            self.assertEqual(rec["status"], "completed")
        self.assertEqual(self.p.usage()["experiments"], 13)

    async def test_table_and_citations_round_trip(self):
        p = self.p
        team = Team(p, None)
        script = """
import os, pandas as pd
rows = pd.read_csv(os.environ["OTB_DATA"], nrows=10)
groups = rows.groupby(["STATE", "YEAR"])[["AGEP"]].mean()
report({"mean": rows.AGEP.mean(), "tiny": 1e-8, "n": len(rows)}, table=groups)
"""
        result = await team.experiment("lead", "table", script=script)
        self.assertEqual(result["export"]["format"], "csv")
        data = p.evidence.exports(["table"])["table"].decode()
        self.assertEqual(data.splitlines()[0], "STATE,YEAR,AGEP")
        self.assertIn("0.00000001 [@", result["citations"][1])
        body = " ".join(result["citations"]) + " [arxiv:2108.04884]"
        draft, report = team.prepare("review", dict(manuscript_markdown=body))
        self.assertEqual([c["metric"] for c in draft["claims"]], ["mean", "tiny", "n"])
        self.assertEqual(report["errors"], [])
        self.assertTrue(p.evidence.verify(result["receipt"]))
        rerun = await replay(p, p.evidence.ancestors(["table"]))
        self.assertTrue(rerun[result["receipt"]]["reproduced"])

    async def test_grouped_metrics_from_worker_to_replay(self):
        p = self.p
        team = Team(p, None)
        script = """
import pandas as pd
report({"test":{"auc":0.76, "n":32}}, table=pd.DataFrame({"n":[32]}))
"""
        result = await team.experiment("lead", "scores", script=script)
        self.assertEqual(result["metrics"], {"test.auc": 0.76, "test.n": 32})
        rid = result["receipt"]
        self.assertTrue(p.evidence.verify(rid))
        match = p.measurements("lead", result["citations"][0])
        row, = match["sources"][rid]["results"]
        draft, _ = team.prepare("review", dict(manuscript_markdown=row["insert"] + " [arxiv:2108.04884]"))
        self.assertEqual(draft["claims"][0]["metric"], "test.auc")
        rerun = await replay(p, p.evidence.ancestors(["scores"]))
        self.assertTrue(rerun[rid]["reproduced"])
        for name, code, message in (
            ("ambiguous", 'report({"test":{"auc":1},"test.auc":2})', "Duplicate metric path"),
            ("labels", 'report({"test":{"auc":"ok"}})', "test.auc"),
        ):
            failed = await team.experiment("lead", name, script=code)
            self.assertIn(message, failed["error"])
            self.assertNotIn(name, p.artifacts("lead"))
        log = await team.experiment("lead", "explore", script='print("rows=32")')
        self.assertEqual(log["log"].strip(), "rows=32")
        self.assertEqual(log["status"], "explored")
        self.assertFalse(log["citable"])
        self.assertTrue(p.evidence.verify(log["receipt"]))
        self.assertNotIn("citations", log)
        self.assertNotIn("explore", p.artifacts("lead"))
        failed = await team.experiment("lead", "partial", script='print("rows=32")\nraise KeyError("STATE")')
        self.assertEqual(failed["status"], "failed")
        self.assertFalse(failed["citable"])
        self.assertEqual(failed["log"].strip(), "rows=32")

    async def test_malformed_measurement_is_not_exploration(self):
        team = Team(self.p, None)
        for i, script in enumerate([
            "print('{broken')",
            'print("{}")',
            'print("   ")',
            'print("summary"); report({"auc": "invalid"})',
            'import os; open(os.environ["OTB_OUTPUT"], "w").write("{}"); print("done")',
        ]):
            result = await team.experiment("lead", f"bad{i}", script=script)
            self.assertEqual(result["status"], "invalid_output", result)

    async def test_json_instrument_measurements(self):
        with tempfile.TemporaryDirectory(dir=self.p.run) as folder:
            class Instrument(ResearchTask):
                commission = "instrument"
                data = Path(folder) / "measurements.json"
                data_description = "JSON object with a series of detector readings"

                def brief(self):
                    return "Estimate the mean reading and state the units."

            Instrument.data.write_text('{"readings":[3.0, 5.5, 6.5]}')
            with patch.dict(CASES, {"instrument": Instrument()}):
                p = Project("instrument", self.library, Pool())
        self.addCleanup(shutil.rmtree, p.run)
        self.addCleanup(p.close)

        class Reviewer:
            async def decide(self, messages, request):
                return {"issues": []}, {}

        team = Team(p, lambda _: Reviewer())
        result = await team.experiment("lead", "signal", script="""
import json, os, statistics
path = os.environ["OTB_DATA"]
assert path.endswith(".json")
with open(path) as f:
    values = json.load(f)["readings"]
report({"mean_mV": statistics.mean(values)})
""")
        self.assertEqual(result["metrics"], {"mean_mV": 5.0})
        text = f"Mean signal {result['citations'][0]} mV. [arxiv:2108.04884]"
        args = dict(manuscript_markdown=text)
        await team.act("lead", "review", args)
        final = team.submit(args)
        self.assertEqual(packet(p, final)["probes"]["method_hints"], [])
        bind_document(p, "final", final)
        assessment = await check(p, final, dict(supported=True, closure={}))
        self.assertTrue(assessment["accepted"], assessment)

    async def test_shared_export_and_revisions(self):
        p = self.p
        upstream = await p.experiment("lead", "table", EXPORT, [])
        p.spawn_member("b", "verify", "analyze", [])
        with self.assertRaises(PermissionError):
            await p.experiment("b", "analysis", DERIVE, ["table"])
        p.merge_handoff(["table"], "b", "continue")
        rec = await p.experiment("b", "analysis", DERIVE, ["table"])
        self.assertEqual(rec["input_files"]["table"], upstream["export"]["sha256"])
        rid = rec["receipt_id"]
        draft = dict(
            paper=f"0.33 [@{rid}:ratio] [arxiv:2108.04884]",
            claims=[
                dict(
                    target_id="T",
                    aspect="ratio",
                    slice="sample",
                    receipt=rid,
                    metric="ratio",
                    value=1 / 3,
                )
            ],
        )
        self.assertIn(upstream["receipt_id"], packet(p, draft)["evidence"])
        record(p, draft, [dict(id="x")])
        self.assertTrue(p.lookup("b", "T", "ratio")["ratio"][0]["excerpt"])
        record(p, dict(draft, paper=draft["paper"] + " New draft."), [dict(id="y")])
        self.assertEqual(
            len(json.loads((p.run / "review.json").read_text())["rounds"]), 2
        )
        final = dict(
            draft,
            paper=draft["paper"] + " Updated interpretation.",
            responses={
                k: dict(action="narrow", explanation="Sample only") for k in ("x", "y")
            },
        )
        bind_document(p, "final", final)
        verdict = dict(
            supported=True,
            closure={"x": "resolved", "y": "partially_resolved"},
            nonblocking=["y"],
        )
        result = await check(p, final, verdict)
        self.assertTrue(result["accepted"], result)
        self.assertEqual(len(result["integrity"]["reruns"]), 2)
        self.assertTrue(
            probes(p, dict(draft, paper=draft["paper"].replace("0.33", "0.35")))[
                "errors"
            ]
        )
        (p.run / upstream["receipt_id"] / "artifact.json").write_text("{}")
        self.assertFalse(p.evidence.verify(upstream["receipt_id"]))
        affected = p.invalidate("table", "new data")
        self.assertIn("paper.final", affected)
        self.assertFalse(p.lookup("b", "T", "ratio")["ratio"])

    async def test_wait_any_cancels_running_tool(self):
        p = self.p
        running = asyncio.Event()
        original = p.pool.run

        async def run(*args):
            running.set()
            return await original(*args)

        p.pool.run = run
        steps = iter(
            [
                (
                    "spawn_member",
                    dict(name="slow", role="analyst", goal="estimate", reads=[]),
                ),
                (
                    "spawn_member",
                    dict(name="early", role="reader", goal="find flaw", reads=[]),
                ),
                ("wait_any", dict(names=["slow", "early"])),
                ("cancel_member", dict(name="slow", reason="revised premise")),
                ("sleep", {}),
            ]
        )

        class Stop(Exception):
            pass

        class Agent:
            def __init__(self, name):
                self.name = name

            async def decide(self, messages, request):
                if self.name == "slow":
                    return dict(
                        tool="experiment",
                        args=dict(
                            name="estimate", script="while True: pass", inputs=[]
                        ),
                    ), {}
                if self.name == "early":
                    await running.wait()
                    await asyncio.sleep(0.12)
                    return dict(tool="sleep", args={}), {}
                tool, args = next(steps)
                if tool == "cancel_member":
                    result = json.loads(messages[-1]["content"])["updates"][-1][
                        "result"
                    ]
                    assert list(result) == ["early"]
                if tool == "sleep":
                    raise Stop()
                return dict(tool=tool, args=args), {}

        team = Team(p, Agent)
        with self.assertRaises(Stop):
            await asyncio.wait_for(team.research(), 4)
        self.assertEqual(p.members["slow"].state, "cancelled")
        self.assertIn("tool_cancelled", (p.run / "events.jsonl").read_text())
        self.assertNotIn("estimate", p.evidence.nodes)

    async def test_stream_and_history(self):
        p = self.p
        text = '<think>planning</think>\n```json\n{"tool":"sleep","args":{}}\n```'

        async def respond(request):
            self.assertEqual(request.headers["X-OTB-Run"], p.run.name)
            self.assertEqual(request.headers["X-OTB-Depth"], "0")
            body = json.loads(request.content)
            self.assertTrue(body["stream"])
            self.assertEqual(body["max_tokens"], 2048)
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(body["response_format"], {"type": "json_object"})
            data = [
                {"choices": [{"delta": {"content": chunk}}]}
                for chunk in (text[:20], text[20:])
            ]
            data.append(
                {
                    "choices": [],
                    "usage": {
                        "completion_tokens": 7,
                        "prompt_tokens_details": {"cached_tokens": 40},
                    },
                }
            )
            return httpx.Response(
                200,
                text="".join("data: " + json.dumps(x) + "\n\n" for x in data)
                + "data: [DONE]\n\n",
            )

        service = ChatCompletions(
            "http://example.invalid/v1",
            "test",
            metadata=True,
            generation=dict(
                max_tokens=2048, chat_template_kwargs=dict(enable_thinking=False)
            ),
        )
        await service.client.aclose()
        service.client = httpx.AsyncClient(
            base_url="http://example.invalid/v1/",
            transport=httpx.MockTransport(respond),
        )
        self.addAsyncCleanup(service.client.aclose)
        messages = [dict(role="system", content="system")]
        for i in range(2):
            messages.append(dict(role="user", content=str(i)))
            action = await p.decide(JsonAgent(service), "lead", messages)
            self.assertEqual(action["tool"], "sleep")
        events = [
            json.loads(x) for x in (p.run / "events.jsonl").read_text().splitlines()
        ]
        usage = events[-1]["usage"]
        self.assertIn("ttft_s", usage)
        self.assertIn("tpot_s", usage)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 40)
        self.assertEqual(events[-2]["prefix"], 2)
        self.assertEqual(len(events[-2]["suffix"]), 1)
        self.assertEqual(events[-4]["suffix"] + events[-2]["suffix"], messages)

    async def test_agent_can_repair_actions(self):
        p = self.p
        p.spawn_member("a", "analysis", "repair", [])
        seq = iter(["invalid", '{"tool":"publish"}', '{"tool":"sleep","args":{}}'])

        class Service:
            async def generate(self, messages, request):
                return next(seq), {}

        await Team(p, lambda name: JsonAgent(Service())).run_member("a")
        self.assertEqual(p.members["a"].state, "sleeping")
        self.assertIn("tool_error", json.dumps(p.members["a"].messages))

    async def test_same_name_reservation(self):
        p = self.p
        future = asyncio.create_task(p.experiment("lead", "a", EXPORT, []))
        await asyncio.sleep(0)
        with self.assertRaises(ValueError):
            await p.experiment("lead", "a", EXPORT, [])
        await future
        p.spawn_member("b", "verify", "analyze", [])
        with self.assertRaises(PermissionError):
            await p.experiment("b", "other", DERIVE, ["a"])
        self.assertEqual(p.usage()["experiments"], 1)
        self.assertEqual(len(p.evidence.receipts), 1)

    async def test_review_change_and_invalidation(self):
        p = self.p
        submissions = []

        class Review:
            async def decide(self, messages, request):
                data = json.loads(messages[1]["content"])
                if "reviews" in data:
                    submissions.extend(data["reviews"])
                    return dict(supported=True, closure={}), {}
                return {"issues": []}, {}

        team = Team(p, lambda _: Review())
        result = await p.experiment("lead", "table", EXPORT, [])
        rid = result["receipt_id"]
        draft = dict(
            manuscript_markdown=f"30000 [@{rid}:n] [arxiv:2108.04884]",
            sources=["v1"],
        )
        p.publish_artifact("lead", "v1", "original", [])
        await team.act("lead", "review", draft)
        await team.act("lead", "review", draft)
        self.assertEqual(len(p.reviews), 1)
        p.invalidate("v1", "updated source")
        p.publish_artifact("lead", "v2", "renewed", [])
        revised = dict(draft, sources=["v2"])
        await team.act("lead", "review", revised)
        await team.judge(team.submit(revised))
        self.assertEqual([v["sources"] for v in p.reviews], [["v1"], ["v2"]])
        self.assertEqual(submissions, [
            dict(round=i, timestamp_ns=v["timestamp_ns"], issues=v["issues"])
            for i, v in enumerate(p.reviews, 1)
        ])

    async def test_cancel_even_if_abort_fails(self):
        class Inference:
            async def decide(self, messages, request):
                await asyncio.Future()

            async def cancel(self, request):
                raise RuntimeError("abort unavailable")

        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(self.p.decide(Inference(), "lead", []), 0.05)
        log = (self.p.run / "events.jsonl").read_text()
        self.assertIn("abort_error", log)
        self.assertIn("inference_cancelled", log)

    async def test_reviewer_invalidates_upstream_and_rebuilds(self):
        p = self.p

        class Review:
            async def decide(self, messages, request):
                data = json.loads(messages[1]["content"])
                if data["previous_issues"]:
                    return {"issues": []}, {}
                return {
                    "issues": [
                        dict(
                            id="R1",
                            target_id="T",
                            aspect="sampling",
                            request="Verify the split.",
                            invalidate=["table"],
                        )
                    ]
                }, {}

        async def analyze(source, name):
            await p.experiment("lead", source, EXPORT, [])
            rec = await p.experiment(
                "lead", name, DERIVE.replace('"table"', json.dumps(source)), [source]
            )
            rid = rec["receipt_id"]
            return dict(
                paper=f"0.33 [@{rid}:ratio] [arxiv:2108.04884]",
                claims=[dict(target_id="T", receipt=rid, metric="ratio", value=0.33)],
            )

        team = Team(p, lambda _: Review())
        p.publish_artifact("lead", "other", "separate branch", [])
        first = await analyze("table", "estimate")
        await team.act("lead", "review", {"manuscript_markdown": first["paper"]})
        affected = {k for k, v in p.evidence.nodes.items() if v["stale"]}
        self.assertEqual(affected, {"table", "estimate", "paper.draft", "review"})
        self.assertTrue(probes(p, first)["errors"])
        second = await analyze("new_table", "new_estimate")
        await team.act("lead", "review", {"manuscript_markdown": second["paper"]})
        rid = second["claims"][0]["receipt"]
        final = dict(
            second,
            responses={
                "R1": dict(
                    action="experiment",
                    receipt=rid,
                    explanation="Recomputed with a new split.",
                )
            },
        )
        bind_document(p, "final", final)
        result = await check(p, final, dict(supported=True, closure={"R1": "resolved"}))
        self.assertTrue(result["accepted"], result)
        self.assertEqual(len(result["integrity"]["reruns"]), 2)
        self.assertNotIn(first["claims"][0]["receipt"], result["integrity"]["reruns"])

    async def test_frozen_model_requires_public_evidence(self):
        p = Project("A13-V1", self.library, Pool())
        self.addCleanup(shutil.rmtree, p.run)
        self.addCleanup(p.close)
        predict = """
import json,os
with open(os.environ["OTB_DATA"]) as f:
    assert "Y" not in next(f).strip().split(",")
    n=sum(1 for _ in f)
print(json.dumps({"scores":{"other":[0.5]*n}}))
"""
        script = EXPORT.replace(
            '"export":"json"', '"export":"json","public_rows":list(range(1200))'
        )
        rec = await p.experiment("lead", "model", script, [], predict=predict)
        rid = rec["receipt_id"]
        draft = dict(
            paper=f"30000 [@{rid}:n] [arxiv:2108.04884]",
            claims=[dict(target_id="T", receipt=rid, metric="n", value=30000)],
        )
        record(p, draft, [])
        final = dict(draft, responses={})
        bind_document(p, "final", final)
        result = await check(p, final, dict(supported=True, closure={}, mechanism="undetermined"))
        self.assertFalse(result["accepted"])
        entry = result["diagnostic"]["runs"][rid]
        self.assertEqual(entry["public"]["n"], 1200)
        self.assertEqual(entry["public"]["status"], "completed")
        self.assertEqual(entry["public"]["reproduced"], {})
        self.assertEqual(entry["status"], "public_check_failed")
        self.assertNotIn("metrics", entry)
