import asyncio
import hashlib
import json
import shutil
import unittest

import httpx

from otb import ROOT
from otb.adapter import ChatCompletions, JsonAgent
from otb.assessment import bind_document, check, data_controls, probes, record
from otb.library import Library
from otb.runtime import Project
from otb.sandbox import Pool
from otb.team import Team

COUNT = """
import json,os
with open(os.environ['OTB_DATA']) as stream:
    n = sum(1 for _ in stream)-1
print(json.dumps({"metrics":{"n":n},"plot":["n"]}))
"""


class Research(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = Library()

    def setUp(self):
        self.p = Project("A13-V1", self.lib, Pool())
        self.addCleanup(shutil.rmtree, self.p.run)
        self.addCleanup(self.p.close)

    def test_task_contract(self):
        from scenarios.research.folktables.catalog import CASES

        natural = [case for case in CASES.values() if case.track == "natural"]
        self.assertEqual(len(CASES), 20)
        self.assertEqual([t.commission for t in natural], [f"A{i:02d}" for i in range(1, 13)])
        self.assertEqual(len({task.brief() for task in CASES.values()}), 14)
        self.assertEqual({t.panel for t in natural}, {"observed"})
        self.assertEqual({t.mas_delegates for t in natural}, {1})
        for name in ("A13", "A14"):
            group = [CASES[f"{name}-V{i}"] for i in range(1, 5)]
            self.assertEqual({t.commission for t in group}, {name})
            self.assertEqual({t.mas_delegates for t in group}, {2})
            self.assertEqual(len({t.brief() for t in group}), 1)
            self.assertEqual(len({t.mechanism for t in group}), 4)
            manifests = [json.loads(t.data.with_name("manifest.json").read_text()) for t in group]
            self.assertEqual({m["rows"] for m in manifests}, {30000})
            self.assertEqual(len({m["sha256"] for m in manifests}), 4)

    def test_paired_short_inputs(self):
        import pandas as pd
        from scenarios.research.folktables.catalog import CASES

        for task in {t.panel: t for t in CASES.values()}.values():
            full = pd.read_csv(task.full_data)
            short = pd.read_csv(task.data)
            self.assertEqual(len(full), 120000)
            cells = ["STATE", "YEAR"]
            self.assertEqual(short.groupby(cells).size().tolist(), [600] * 50)
            expected = full.groupby(cells).head(600).reset_index(drop=True)
            pd.testing.assert_frame_equal(short, expected)

        full = Project("A13-V1", self.lib, Pool(), full_data=True)
        self.addCleanup(shutil.rmtree, full.run)
        self.addCleanup(full.close)
        for project, source in ((full, full.task.full_data), (self.p, self.p.task.data)):
            # Runs and input data may be on separate volumes.
            self.assertFalse(project.data.is_symlink())
            original = source.read_bytes()
            self.assertEqual(project.data.read_bytes(), original)
            self.assertEqual(project.snapshot, hashlib.sha256(original).hexdigest())
        self.assertNotEqual(full.snapshot, self.p.snapshot)

    def test_hidden_panels(self):
        import pandas as pd

        root = ROOT / "private/folktables"
        signals = json.loads((root / "signals.json").read_text())
        self.assertGreater(signals["heterogeneous"]["male_rate_delta"], 0)
        self.assertLess(signals["heterogeneous"]["female_rate_delta"], 0)
        self.assertEqual(signals["heterogeneous"]["other_labels_changed"], 0)
        self.assertLess(signals["measurement"]["hours_delta"], 0)
        self.assertGreater(signals["latent"]["other_labels_changed"], 0)
        panels = {k: pd.read_csv(root / k / "data.csv") for k in ("stable", "heterogeneous", "measurement", "latent")}
        base = panels["stable"]
        self.assertEqual(len(base), 30000)
        for data in panels.values():
            self.assertEqual(list(data), list(base))
            self.assertTrue(
                data.drop(columns=["WKHP", "Y"]).equals(
                    base.drop(columns=["WKHP", "Y"])
                )
            )
        self.assertTrue(panels["measurement"].Y.equals(base.Y))
        self.assertTrue(panels["measurement"].WKHP.equals(panels["latent"].WKHP))
        self.assertTrue(panels["heterogeneous"].WKHP.equals(base.WKHP))

    def test_policy_panels(self):
        import pandas as pd
        from scenarios import CASES

        tasks = [CASES[f"A14-V{i}"] for i in range(1, 5)]
        signals = json.loads((tasks[0].evaluation_root / "signals.json").read_text())
        for source in ("data", "full_data", "holdout"):
            base, rates, school, mixed = [
                pd.read_csv(t.evaluation_root / t.panel / "data.csv" if source == "holdout"
                            else getattr(t, source)) for t in tasks
            ]
            shifted = base.STATE.isin(["TX", "GA", "FL", "NC"]) & base.YEAR.ge(2018)
            for panel in (rates, school, mixed):
                self.assertTrue(base[~shifted].equals(panel[~shifted]))
                self.assertTrue(base.drop(columns=["Y", "SCHL"]).equals(panel.drop(columns=["Y", "SCHL"])))
            self.assertTrue(base.SCHL.equals(rates.SCHL))
            self.assertTrue(base.Y.equals(school.Y))
            self.assertTrue(school.SCHL.equals(mixed.SCHL))
            self.assertEqual(set(base.SCHL - school.SCHL), {0, 3})
            change = (rates.Y - base.Y)[shifted].groupby(base.STATE[shifted]).mean()
            for state in ("TX", "GA"):
                self.assertGreater(change[state], 0)
            for state in ("FL", "NC"):
                self.assertLess(change[state], 0)
            if source == "holdout":
                self.assertEqual(len(base), 30000)
                self.assertEqual(signals["policy_rates"]["rate_delta_by_state"], change.to_dict())
                self.assertEqual(signals["policy_mixed"]["school_changed"], (base.SCHL != mixed.SCHL).sum())

    def test_policy_cost(self):
        import pandas as pd
        from scenarios.research.folktables.holdout import measure

        frame = pd.DataFrame(dict(SEX=[1, 1, 2, 2], Y=[0, 1, 0, 1]))
        scores = {"base": [1 / 3, 0.3, 0, 0.4], "other": [0, 1, 0, 1]}
        result = measure(scores, frame, "base", policy=True)
        self.assertEqual(result["base_cost"], 0.75)
        self.assertEqual(result["other_delta_cost"], -0.75)
        self.assertNotIn("base_cost", measure(scores, frame, "base"))

    def test_library(self):
        lib = self.lib
        self.assertEqual(
            lib.db.execute("select count(*) from paper").fetchone()[0], 6000
        )
        pid = lib.search("Folktables retiring adult")[0]["id"]
        self.assertEqual(pid, "2108.04884")
        self.assertGreater(len(lib.read(pid)), 12000)
        self.assertTrue(lib.read(pid, part="tables"))
        self.assertTrue(lib.read(pid, part="references"))

    async def test_boundary(self):
        # A canary in the same private directory exercises the policy without reading a key.
        canary = ROOT / "private" / self.p.run.name
        canary.write_text("private")
        self.addCleanup(canary.unlink)
        script = f"""
import os,socket
assert 'OTB_API_KEY' not in os.environ
assert os.environ["CUDA_VISIBLE_DEVICES"]==""
checks = [lambda: open({str(canary)!r}), lambda: open("cross-run", "w"),
          lambda: socket.socket(), lambda: os.fork(), lambda: open("/proc/self/environ")]
for operation in checks:
    try: operation()
    except PermissionError: continue
    raise AssertionError(operation)
print("isolated")
"""
        value = await self.p.pool.run(script, self.p.data, {})
        self.assertEqual(value["stdout"].strip(), "isolated", value["stderr"])

    async def test_report_separates_logs_and_measurements(self):
        p = self.p
        script = """
import numpy as np, os
with open(os.environ["OTB_DATA"]) as f:
    n = np.int64(sum(1 for _ in f) - 1)
print("sample", n)
report({"n": n}, plot=["n"])
"""
        view = await Team(p, None).act("lead", "experiment", dict(name="sample", script=script))
        rid = view["receipt"]
        self.assertEqual(view["metrics"], {"n": 30000})
        self.assertEqual(view["name"], "sample")
        self.assertEqual(view["log"].strip(), "sample 30000")
        self.assertEqual(view["figure"], f"{rid}/figure.svg")
        self.assertTrue(p.evidence.verify(rid))
        self.assertEqual(json.loads((p.run / rid / "stdout").read_text())["metrics"], view["metrics"])
        invalid = await Team(p, None).act("lead", "experiment", dict(
            name="labels", script='report({"source": "CA", "rows": [1, 2]})'
        ))
        self.assertEqual(invalid["status"], "invalid_output")
        self.assertIn("source", invalid["error"])
        self.assertIn("rows", invalid["error"])
        self.assertNotIn("labels", p.artifacts("lead"))

    async def test_report_numpy_keys_and_row_indices(self):
        team = Team(self.p, None)
        script = """
import numpy as np
report({np.int64(2019): np.float64(.42)}, plot=[2019], public_rows=np.array([1, 3]))
"""
        result = await team.experiment("lead", "years", script=script)
        self.assertEqual(result["metrics"], {"2019": 0.42})
        figure = self.p.inspect_figure("lead", result["receipt"])
        self.assertEqual(figure["values"], result["metrics"])
        output = json.loads((self.p.run / result["receipt"] / "stdout").read_text())
        self.assertEqual(output["public_rows"], [1, 3])
        conflict = await team.experiment(
            "lead", "duplicate", script='report({2019: 1, "2019": 2})'
        )
        self.assertIn("unique text name", conflict["stderr"])
        self.assertNotIn("duplicate", self.p.artifacts("lead"))

    async def test_nested_numpy_keys_are_citable_and_collisions_fail(self):
        team = Team(self.p, None)
        result = await team.experiment("lead", "by_year", script="""
import numpy as np
report({"test": {np.int64(2019): {"auc": np.float64(.72)}},
        "groups": [{np.int64(1): "CA"}]})
""")
        self.assertEqual(result["metrics"], {"test.2019.auc": 0.72})
        rec = self.p.evidence.receipts[result["receipt"]]
        self.assertEqual(rec["labels"], {"groups": [{"1": "CA"}]})
        self.assertTrue(self.p.evidence.verify(result["receipt"]))
        conflict = await team.experiment(
            "lead", "collision", script='report({"test": {2019: 1, "2019": 2}})'
        )
        self.assertIn("unique text name", conflict["stderr"])

    async def test_worker_cpu_and_memory(self):
        import os

        pool = Pool(2, threads=3, memory_gib=6)
        offline = pool.offline_pool(1)
        self.assertEqual(offline.config(), dict(pool.config(), slots=1))
        script = """
import os, json, mmap, threading
cpus = sorted(os.sched_getaffinity(0))
assert len(cpus) == int(os.environ["OMP_NUM_THREADS"])
barrier = threading.Barrier(len(cpus))
def worker():
    barrier.wait()
workers = [threading.Thread(target=worker) for _ in cpus]
for thread in workers: thread.start()
for thread in workers: thread.join()
with mmap.mmap(-1, 4 << 30):
    print(json.dumps(cpus))
"""
        rows = await asyncio.gather(*(p.run(script, self.p.data, {}) for p in (pool, pool, offline)))
        for row in rows:
            self.assertEqual(row["status"], "completed", row["stderr"])
        groups = [json.loads(row["stdout"]) for row in rows]
        if len(os.sched_getaffinity(0)) >= 9:
            self.assertEqual(len(set().union(*groups)), 9)

    async def test_scientific_worker(self):
        script = """
import lightgbm as lgb
import numpy as np
import matplotlib.pyplot as plt
x=np.arange(200).reshape(100,2)
model=lgb.LGBMClassifier(n_jobs=1,n_estimators=2,verbosity=-1).fit(x,x[:,0]>100)
print(model.n_estimators_)
"""
        result = await self.p.pool.run(script, self.p.data, {})
        self.assertEqual(result["stdout"].strip(), "2", result["stderr"])

    async def test_timeout_and_tool_cancel(self):
        p = self.p
        self.assertIsNone(p.pool.timeout)
        result = await Pool(timeout=0.15).run("while True: pass", p.data, {})
        self.assertEqual(result["status"], "timeout")
        p.spawn_member("branch", "science", "test", [])
        p.members["branch"].task = asyncio.create_task(
            p.experiment("branch", "abandoned", "while True: pass", [])
        )
        await asyncio.sleep(0.2)
        await p.cancel_member("branch", "new evidence")
        state = await Team(p, None).act("lead", "wait", dict(name="branch"))
        self.assertEqual(state["state"], "cancelled")
        events = map(json.loads, (p.run / "events.jsonl").read_text().splitlines())
        cancelled, = [e for e in events if e["event"] == "tool_cancelled"]
        self.assertGreater(cancelled["cpu_s"], 0)
        self.assertGreater(cancelled["peak_rss_kib"], 0)
        self.assertGreater(cancelled["init_s"], 0)
        self.assertGreater(cancelled["script_s"], 0)
        self.assertNotIn("abandoned", p.evidence.nodes)

    async def test_lineage_and_permissions(self):
        p = self.p
        result = await p.experiment("lead", "obs", COUNT, [])
        rid = result["receipt_id"]
        self.assertTrue(p.evidence.verify(rid))
        p.spawn_member("a", "audit", "test", [])
        with self.assertRaises(PermissionError):
            p.inspect_figure("a", rid)
        handoff = p.merge_handoff(["obs"], "a", "summary", "inspect")
        figure = p.inspect_figure("a", rid)
        signature = figure.pop("signature")
        self.assertEqual(figure["values"], {"n": 30000})
        self.assertEqual(signature, p.evidence.sign(figure))
        with self.assertRaises(TypeError):
            await Team(p, None).act(
                "lead", "publish", dict(name="bad", content={}, inputs=[], receipt=rid)
            )
        p.publish_artifact("a", "a1", "analysis", ["obs"])
        p.publish_artifact("lead", "b1", "unaffected", [])
        self.assertEqual(p.invalidate("obs", "test"), ["a1", handoff, "obs"])
        self.assertFalse(p.evidence.current("b1")["stale"])
        with self.assertRaises(ValueError):
            p.inspect_figure("lead", rid)
        (p.run / rid / "figure.svg").write_text("invalid")
        self.assertFalse(p.evidence.verify(rid))

    async def test_constant_and_duplicate_claim(self):
        p = self.p
        result = await p.experiment(
            "lead",
            "obs",
            """input_name="OTB_DATA"
print('{"metrics":{"n":1}}')""",
            [],
        )
        rid = result["receipt_id"]
        text = f"1.000000 [@{rid}:n] [arxiv:2108.04884] 21.000000 [@{rid}:n]"
        problem = probes(
            p,
            dict(
                paper=text,
                claims=[dict(receipt=rid, metric="n", target_id="T", value=1)],
            ),
        )
        self.assertTrue(problem["errors"])
        empty = p.run / "empty"
        empty.touch()
        self.assertTrue(await data_controls(p, p.evidence.nodes, empty))

    async def test_derived_data_controls(self):
        p = self.p
        await p.experiment("lead", "obs", COUNT, [])
        await p.experiment(
            "lead",
            "calc",
            """import json
n=json.load(open("inputs.json"))["obs"]["n"]
print(json.dumps({"metrics":{"double":2*n}}))""",
            ["obs"],
        )
        bogus = await p.experiment(
            "lead",
            "constant",
            """source="OTB_DATA"
print('{"metrics":{"x":2}}')""",
            ["obs"],
        )
        empty = p.run / "empty.csv"
        empty.touch()
        problems = await data_controls(p, p.evidence.nodes, empty)
        self.assertEqual(
            problems, ["Same metrics on empty data " + bogus["receipt_id"]]
        )

    async def test_nonempty_control_detects_constants_and_label_leakage(self):
        p = self.p
        data = """import csv, os
with open(os.environ["OTB_DATA"]) as stream:
    y = [int(row["Y"]) for row in csv.DictReader(stream)]
assert y
"""
        fixed = await p.experiment("lead", "fixed", data + 'report({"model":{"accuracy":0.83}, "n":len(y)})')
        leak = await p.experiment("lead", "leak", data + """
from sklearn.metrics import roc_auc_score
report({"test":{"auc":roc_auc_score(y, y)}, "n":len(y)})
""")
        await p.experiment("lead", "binary", data + 'report({"classes":len(set(y))})')
        empty = p.run / "empty.csv"
        empty.touch()
        results = {}
        problems = await data_controls(p, p.evidence.nodes, empty, sample_results=results)
        self.assertEqual(problems, [])
        for receipt, key in ((fixed, "model.accuracy"), (leak, "test.auc")):
            row = results[receipt["receipt_id"]]
            self.assertEqual(row["unchanged_metrics"], [key])
            self.assertEqual(row["compared_metrics"], 2)

    async def test_handoff_at_turn_boundary(self):
        p = self.p
        p.spawn_member("a", "writer", "summarize", [])
        p.publish_artifact("lead", "study", "finding", [])
        actor = p.members["a"]
        actor.messages.append({"role": "user", "content": "old"})
        actor.messages.append(
            dict(role="assistant", content='{"tool":"sleep","args":{}}')
        )
        actor.inbox.append("pending")
        with self.assertRaises(KeyError):
            p.merge_handoff(["study", "missing"], "a", "summary")
        self.assertEqual(actor.inbox, ["pending"])
        self.assertFalse(actor.compact)
        self.assertFalse(actor.reads)
        p.merge_handoff(["study"], "a", "summary", "new")
        self.assertEqual(actor.messages[0]["content"], "old")
        turns = []

        class Writer:
            async def decide(self, messages, request):
                if "Summarize" in messages[-1]["content"]:
                    assert messages[1]["content"] == "old"
                    return {"summary": "prior decisions"}, {}
                turns.extend(messages)
                return {"tool": "sleep", "args": {}}, {}

        await Team(p, lambda name: Writer()).run_member("a")
        self.assertEqual([m["role"] for m in turns], ["system", "user"])
        self.assertEqual(json.loads(turns[1]["content"])["summary"], "prior decisions")
        updates = json.loads(turns[1]["content"])["updates"]
        self.assertEqual(updates[0], "pending")
        self.assertEqual(updates[1]["note"], "new")
        self.assertEqual(p.evidence.current(updates[1]["handoff"])["inputs"], ["study"])

    async def test_review_registration(self):
        p = self.p
        for name in ("paper.draft", "review", "paper.final"):
            with self.assertRaises(ValueError):
                p.publish_artifact("lead", name, "reserved", [])
            with self.assertRaises(ValueError):
                await p.experiment("lead", name, COUNT, [])
        rec = await p.experiment("lead", "obs", COUNT, [])
        rid = rec["receipt_id"]
        draft = dict(
            manuscript_markdown=f"30000.000000 [@{rid}:n] [arxiv:2108.04884]",
            sources=["missing"],
        )

        class Reviewer:
            async def decide(self, messages, request):
                return {"issues": []}, {}

        team = Team(p, lambda name: Reviewer())
        before = p.usage()["calls"]["team"]
        with self.assertRaises(PermissionError):
            await team.act("lead", "review", draft)
        self.assertIsNone(team.issues)
        self.assertEqual(p.usage()["calls"]["team"], before)
        self.assertNotIn("paper.draft", p.evidence.nodes)
        draft["sources"] = []
        from unittest.mock import patch

        with patch("otb.team.record", side_effect=ValueError("registration failed")):
            with self.assertRaises(ValueError):
                await team.act("lead", "review", draft)
        self.assertIsNone(team.issues)
        self.assertEqual(await team.act("lead", "review", draft), [])

    async def test_cancel_inference(self):
        sent = asyncio.Event()
        cancelled = []

        class Slow:
            async def decide(self, messages, request_id):
                sent.set()
                await asyncio.Future()

            async def cancel(self, request_id):
                cancelled.append(request_id)

        team = Team(self.p, lambda name: Slow())
        await team.act(
            "lead",
            "spawn_member",
            dict(name="agent", role="read", goal="test", reads=[]),
        )
        await sent.wait()
        await self.p.cancel_member("agent", "finished")
        self.assertEqual(len(cancelled), 1)

    async def test_openai_contract(self):
        p = self.p
        history = []

        def respond(req):
            messages = json.loads(req.content)["messages"]
            self.assertEqual(req.url.path, "/v1/chat/completions")
            self.assertTrue(req.headers["X-Request-Id"])
            if messages[0]["content"].startswith("Review"):
                if len(messages) == 2:
                    rid = json.loads(messages[1]["content"])["probes"]["figures"][0]
                    reply = {"tool": "inspect_figure", "args": {"receipt": rid}}
                else:
                    self.assertEqual(len(messages), 4)
                    figure = json.loads(messages[-1]["content"])["figure"]
                    self.assertEqual(figure["values"], {"n": 30000})
                    self.assertTrue(figure["signature"])
                    reply = {"issues": []}
            elif messages[0]["content"].startswith("Assess"):
                reply = {"supported": True, "closure": {}, "mechanism": "undetermined"}
            else:
                if history:
                    self.assertEqual(messages[: len(history[-1])], history[-1])
                history.append(messages)
                if len(history) == 1:
                    reply = dict(
                        tool="experiment",
                        args=dict(name="count", script=COUNT, inputs=[]),
                    )
                else:
                    rid = json.loads(messages[3]["content"])["artifacts"]["count"][
                        "receipt"
                    ]
                    submission = dict(
                        manuscript_markdown=f"30000.000000 [@{rid}:n] [arxiv:2108.04884] ![N]({rid}/figure.svg)",
                    )
                    if len(history) == 2:
                        reply = dict(tool="review", args=submission)
                    else:
                        reply = dict(
                            tool="submit", args=dict(**submission, responses={})
                        )
            return httpx.Response(
                200, json={"choices": [{"message": {"content": json.dumps(reply)}}]}
            )

        client = ChatCompletions("http://example.invalid/v1", "mock", stream=False)
        await client.client.aclose()
        client.client = httpx.AsyncClient(
            base_url="http://example.invalid/v1/",
            transport=httpx.MockTransport(respond),
        )
        self.addAsyncCleanup(client.client.aclose)
        team = Team(p, lambda name: JsonAgent(client))
        final = await team.research()
        self.assertEqual(p.usage()["calls"]["team"], 3)
        bind_document(p, "final", final)
        outcome = await check(p, final, await team.judge(final))
        self.assertTrue(outcome["accepted"])
        self.assertEqual(outcome["diagnostic"]["runs"], {})
        self.assertEqual(p.usage()["calls"]["review"], 2)
        self.assertEqual(p.usage()["experiments"], 1)

    async def test_revision_without_retraining(self):
        p = self.p
        rec = await p.experiment("lead", "e1", COUNT, [])
        rid = rec["receipt_id"]
        draft = dict(
            paper=f"30000.000000 [@{rid}:n] [arxiv:2108.04884]",
            claims=[dict(target_id="T", metric="n", receipt=rid, value=30000)],
        )
        record(p, draft, [{"id": "a"}])
        final = dict(
            **draft,
            responses={
                "a": {
                    "action": "narrow",
                    "explanation": "Scope restricted to the sample.",
                }
            },
        )
        final["paper"] += " In this sample."
        bind_document(p, "final", final)
        result = await check(p, final, dict(supported=True, closure={"a": "resolved"}, mechanism="undetermined"))
        self.assertTrue(result["accepted"])
        self.assertEqual(len(p.evidence.receipts), 1)
