"""Exercise the live dialogue and evidence contract without an inference server."""

import asyncio
import json
import shutil
import unittest
from unittest.mock import AsyncMock, Mock

import httpx

from runtime.adapter import ChatCompletions, JsonAgent
from runtime.assessment import (
    audit_graph,
    bind_document,
    check,
    data_controls,
    packet,
    probes,
    record,
    review_page,
    replay,
)
from runtime.library import Library
from runtime.opencode import OpenCode, OutputPages
from runtime.project import Project
from runtime.team import CONTRACT, Team
from queries import CASES
from queries.folktables.holdout import measure, validation_rows


class Transcript:
    def __init__(self, *replies):
        self.replies = iter(replies)
        self.calls = []

    async def generate(self, messages, request):
        roles = [m["role"] for m in messages]
        assert roles == ["system", "user"] + ["assistant", "user"] * (
            len(roles) // 2 - 1
        ), roles
        self.calls.append(messages)
        reply = next(self.replies)
        return (reply if isinstance(reply, str) else json.dumps(reply)), {}


def tool(name, **args):
    return dict(tool=name, args=args)


class Dialogue(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library()

    def setUp(self):
        self.p = Project("A01", self.library, None)
        self.addCleanup(shutil.rmtree, self.p.run)
        self.addCleanup(self.p.close)

    def issue(self, name="table", plot=None, metrics=None, script="pass"):
        p = self.p
        output = dict(metrics=dict(rate=0.015, n=42) if metrics is None else metrics)
        if plot is not None:
            output["plot"] = plot
        rec = p.evidence.issue(
            "lead",
            script,
            p.snapshot,
            {},
            dict(status="completed", stdout=json.dumps(output), stderr=""),
        )
        if rec["status"] == "completed":
            p._publish("lead", name, rec["metrics"], [], rec["receipt_id"])
        return rec

    def draft(self, rid):
        return dict(
            paper=f"0.02 [@{rid}:rate] [arxiv:2108.04884]",
            claims=[dict(target_id="T", receipt=rid, metric="rate", value=0.02)],
        )

    async def test_live_probe_submits_generated_claims(self):
        from scripts.live_team import Probe

        self.p.pool = AsyncMock()
        self.p.pool.run.return_value = dict(status="completed", stdout='{"metrics":{"base":0.8,"n":120}}',
                                            stderr="", export=None, elapsed_s=1)
        paper = dict(manuscript_markdown="Study of transfer.", responses={})
        actors = {
            "reader": Transcript(dict(query="Folktables retiring adult"), dict(id="2108.04884", note="source")),
            "analyst": Transcript(dict(script="pass")),
            "lead": Transcript(paper, paper),
            "reviewer": Transcript(dict(issues=[])),
        }
        final = await Probe(self.p, lambda role: JsonAgent(actors[role])).research()
        self.assertEqual([c["metric"] for c in final["claims"]], ["base", "n"])
        self.assertIn("[arxiv:2108.04884]", final["paper"])

    async def test_offline_timeout_preserves_delivery(self):
        from runtime.batch import evaluate

        p = self.p
        p.research_s = 3.0

        async def stall(*args, **kwargs):
            await asyncio.Event().wait()

        with unittest.mock.patch("runtime.batch.check", stall), unittest.mock.patch.object(p, "close"):
            result = await evaluate(p, None, ({}, 3.0), None, audit="quick", evaluation_timeout=0.02)
        self.assertEqual(result["status"], "evaluation_timeout")
        self.assertEqual(result["delivered_s"], 3.0)
        self.assertGreater(result["evaluation_s"], 0)
        self.assertFalse((p.run / "assessment.json").exists())

    async def test_repair_private_draft_and_replies_without_resending(self):
        rid = self.issue()["receipt_id"]
        issues = [dict(id=uid, target_id="T", aspect="results", request="Clarify") for uid in ("R1", "R2")]
        team = OpenCode(self.p, lambda _: JsonAgent(Transcript({"issues": issues})))
        team.shared, team.final = set(), None

        async def call(method, **args):
            return await team.dispatch("lead", "s", method, args)

        raw = f"Sample [[{rid}:n]]"
        with self.assertRaisesRegex(ValueError, "revision=1"):
            await call("review", manuscript_markdown=raw)
        self.assertFalse(self.p.reviews)
        self.assertEqual((await call("draft", line=1))["text"], raw)
        with self.assertRaises(PermissionError):
            await team.dispatch("other", "other", "draft", {})
        repaired = raw + " [arxiv:2108.04884]"
        self.assertEqual(await call("review", revision=1, edits=[dict(old=raw, new=repaired)]), issues)
        self.assertEqual((await call("draft"))["revision"], 2)
        self.assertEqual((await call("draft", line=1))["text"], repaired)
        self.assertNotIn("[[", self.p.reviews[0]["paper"])
        reply = dict(action="text", explanation="Clarified population.")
        with self.assertRaisesRegex(ValueError, "Missing responses for .*R2"):
            await call("submit", revision=2, edits=[dict(old="Sample", new="Revised sample")], responses={"R1": reply})
        self.assertIsNone(team.final)
        self.assertEqual((await call("draft", issue="R1"))["response"], reply)
        with self.assertRaisesRegex(ValueError, "responses keyed"):
            await call("submit", revision=3, responses=[])
        with self.assertRaisesRegex(ValueError, "Unknown response IDs"):
            await call("submit", revision=3, responses={"R3": reply})
        await call("submit", revision=4, responses={"R3": None, "R2": reply})
        self.assertEqual(team.final["responses"], {"R1": reply, "R2": reply})
        self.assertTrue(team.final["paper"].startswith("Revised sample 42"))
        self.assertTrue(self.p.reviews[0]["paper"].startswith("Sample 42"))
        self.assertEqual(self.p.usage()["review_rounds"], 1)
        self.assertEqual(self.p.usage()["manuscript_errors"], {"review": 1})

    async def test_atomic_edits_and_revalidate_unchanged_receipts(self):
        team = Team(self.p, lambda _: JsonAgent(Transcript({"issues": []})))
        rid = self.issue()["receipt_id"]
        raw = f"One two two\n[[{rid}:n]] [arxiv:2108.04884]"
        await team.request_review(dict(manuscript_markdown=raw))
        for bad in ("two", "", "missing"):
            with self.assertRaisesRegex(ValueError, "unique exact match"):
                team.submit(dict(revision=1, edits=[dict(old="One", new="New"), dict(old=bad, new="3")]))
            self.assertEqual(team.manuscript.read(line=1)["text"], raw)
        with self.assertRaisesRegex(ValueError, "Current revision=1"):
            team.submit(dict(revision=0))
        with self.assertRaisesRegex(ValueError, "either"):
            team.submit(dict(revision=1, manuscript_markdown=raw))
        with self.assertRaisesRegex(ValueError, "Value mismatch"):
            team.submit(dict(revision=1, edits=[dict(old=f"[[{rid}:n]]", new=f"43 [@{rid}:n]")]))
        self.assertIsNone(team.final_credit)
        self.assertEqual(team.manuscript.read()["revision"], 2)
        with self.assertRaisesRegex(ValueError, "Current revision=2"):
            team.submit(dict(revision=1))
        self.p.invalidate("table", "Replaced")
        with self.assertRaisesRegex(ValueError, "stale|Superseded"):
            team.submit(dict(revision=2))
        self.assertIsNone(team.final_credit)

    async def test_parallel_audit_matches_serial_and_joins_cancelled_workers(self):
        p = self.p
        p.task = CASES["A13-V1"]
        rid = self.issue(script='open(os.environ["OTB_DATA"])', metrics={"accuracy": 0.75})["receipt_id"]
        draft = dict(paper=f"0.75 [@{rid}:accuracy] [arxiv:2108.04884]",
                     claims=[dict(target_id="T", receipt=rid, metric="accuracy", value=0.75)])
        record(p, draft, [])
        bind_document(p, "final", draft)
        verdict = dict(supported=True, closure={}, mechanism="undetermined")
        p.pool = AsyncMock(slots=1)
        active = set()
        together = asyncio.Event()
        hold = False

        async def run(script, data, inputs, files=None):
            if data.stem == "empty":
                return dict(status="failed")
            active.add(data)
            try:
                if p.pool.slots == 2:
                    if len(active) == 2:
                        together.set()
                    await together.wait()
                    if hold:
                        await asyncio.Event().wait()
                out = (p.run / rid / "stdout").read_text() if data == p.data else '{"metrics":{"accuracy":0.4}}'
                return dict(status="completed", stdout=out, elapsed_s=1, export=None)
            finally:
                self.assertTrue(data.exists())
                active.remove(data)

        p.pool.run.side_effect = run
        serial = await check(p, draft, verdict, audit="sample")
        p.pool.slots = 2
        async with asyncio.timeout(5):
            parallel = await check(p, draft, verdict, audit="sample")
        self.assertTrue(together.is_set())
        self.assertTrue(serial["accepted"])
        self.assertEqual(parallel, serial)
        self.assertEqual(p.pool.run.await_count, 6)
        together.clear()
        hold = True
        task = asyncio.create_task(check(p, draft, verdict))
        await asyncio.wait_for(together.wait(), timeout=5)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(active)

    async def test_quick_checks_evidence_without_replay(self):
        rid = self.issue()["receipt_id"]
        draft = self.draft(rid)
        result = await check(self.p, draft, audit="quick")
        self.assertTrue(result["validated"])
        self.assertIsNone(result["accepted"])
        self.assertEqual(result["integrity"]["reruns"], {})
        (self.p.run / rid / "experiment.py").write_text("changed")
        self.assertFalse((await check(self.p, draft, audit="quick"))["validated"])

    def test_sample_includes_ancestors_and_ignores_citation_order(self):
        self.issue("split")
        ids = []
        for name in ("a", "b"):
            rec = self.p.evidence.issue("lead", "same script", self.p.snapshot,
                self.p.inputs("lead", ["split"]),
                dict(status="completed", stdout='{"metrics":{"n":42}}', stderr=""))
            ids.append(rec["receipt_id"])
            self.p._publish("lead", name, rec["metrics"], ["split"], ids[-1])
        target, selected = audit_graph(self.p, ids)
        self.assertEqual(set(selected), {"split", target})
        self.assertEqual(audit_graph(self.p, ids[::-1]), (target, selected))

    async def test_context_and_usage_on_invalid_reply(self):
        class Model:
            async def generate(self, messages, request):
                return "broken", dict(
                    prompt_tokens=82, completion_tokens=1, total_tokens=83
                )

        p = self.p
        p.context_length = 100
        with self.assertRaises(ValueError):
            await p.decide(JsonAgent(Model()), "lead", [])
        self.assertTrue(p.members["lead"].compact)
        self.assertEqual(p.usage()["by_member"]["lead"]["prompt_tokens"], 82)

    def test_empty_search_streak(self):
        for query in ("无结果甲", "无结果乙", "无结果丙"):
            self.p.research("lead", "search", query=query)
        events = list(
            map(json.loads, (self.p.run / "events.jsonl").read_text().splitlines())
        )
        self.assertEqual(
            [e["consecutive"] for e in events if e["event"] == "empty_search_streak"],
            [3],
        )

    async def test_read_entire_paper_and_section(self):
        team = Team(self.p, None)
        hit = (await team.act("lead", "search", {"query": "Folktables retiring adult"}))[0]
        for part in ({"paper_id": hit["id"]}, {"paper_id": hit["id"], "section": hit["section"]}):
            args = part
            chunks = []
            while args:
                page = await team.act("lead", "read", args)
                chunks.append(page["text"])
                args = page.get("next")
            self.assertEqual("".join(chunks), self.library.read(**part))
        with self.assertRaisesRegex(ValueError, "Choose a section"):
            await team.act("lead", "read", dict(paper_id=hit["id"], section=0))

    def test_section_numbers_are_local_to_each_paper(self):
        pid = "2303.02011"
        headings = self.library.contents(pid)
        self.assertEqual(list(headings), list(range(1, len(headings) + 1)))
        self.assertTrue(self.library.page(pid, section=4)["text"])
        hits = self.library.search("distribution shift", k=3, paper_id=pid)
        self.assertTrue(hits)
        for hit in hits:
            self.assertEqual(hit["id"], pid)
            self.assertEqual(headings[hit["section"]], hit["heading"])
            self.assertIn(hit["heading"], self.library.read(pid, section=hit["section"]))

    async def test_visible_artifacts_and_metric_feedback(self):
        team = Team(self.p, None)
        rid = self.issue()["receipt_id"]
        self.p.spawn_member("writer", "writer", "summarize")
        self.assertEqual(await team.act("writer", "artifact", {}), {})
        with self.assertRaises(PermissionError):
            await team.act("writer", "artifact", {"name": rid})
        self.assertEqual((await team.act("lead", "artifact", {}))["table"]["receipt"], rid)
        self.assertEqual(await team.act("lead", "artifact", {"name": rid}),
                         await team.act("lead", "artifact", {"name": "table"}))
        with self.assertRaisesRegex(ValueError, "rate, n"):
            self.p.register_evidence("lead", "T", "results", rid, "unknown")
        self.p.invalidate("table", "updated split")
        with self.assertRaisesRegex(ValueError, "Superseded"):
            await team.act("lead", "artifact", {"name": rid})

    async def test_summary_prefix_and_repair(self):
        p = self.p
        p.spawn_member("a", "analyst", "estimate", [])
        replies = Transcript(
            " broken\n", tool("sleep"), {"summary": "retained evidence"}, tool("sleep")
        )
        team = Team(p, lambda name: JsonAgent(replies))
        await team.run_member("a")
        p.publish_artifact("lead", "note", "observation", [])
        p.reopen_member("a", "resume")
        p.merge_handoff(["note"], "a", "summary")
        await team.run_member("a")
        initial, retry, summary, resumed = replies.calls
        self.assertEqual(retry[: len(initial)], initial)
        self.assertEqual(retry[-2]["content"], " broken\n")
        self.assertEqual(summary[: len(retry)], retry)
        self.assertEqual(summary[0]["content"], CONTRACT)
        self.assertEqual(len(resumed), 2)
        state = json.loads(resumed[1]["content"])
        self.assertEqual(state["summary"], "retained evidence")
        self.assertIn("resume", state["updates"])
        events = map(json.loads, (p.run / "events.jsonl").read_text().splitlines())
        self.assertEqual(
            [e["prefix"] for e in events if e["event"] == "inference_start"],
            [0, 2, 4, 1],
        )

    async def test_literature_id_then_complete_manuscript(self):
        rid = self.issue(metrics={"state_mean": 0.13362341444935336})["receipt_id"]
        service = Transcript({"issues": []})
        team = Team(self.p, lambda _: JsonAgent(service))
        for text in ("2108.04884", "[arxiv:2108.04884]", "[@arxiv:2108.04884]"):
            with self.assertRaisesRegex(ValueError, "full research report in manuscript_markdown"):
                await team.act("lead", "review", {"manuscript_markdown": text})
        self.assertFalse(service.calls)
        self.assertFalse(self.p.reviews)
        self.assertNotIn("paper.draft", self.p.evidence.nodes)

        body = (
            "We compared transfer across states [arxiv:2108.04884]. "
            f"The mean was 0.1336 [@{rid}:state_mean].\n"
            f"Table 1. Mean 0.134 [@{rid}:state_mean]."
        )
        args = {"manuscript_markdown": body}
        await team.act("lead", "review", args)
        await team.act("lead", "review", args)
        self.assertEqual(len(service.calls), 1)
        self.assertEqual(self.p.usage()["review_rounds"], 1)
        self.assertEqual(self.p.usage()["manuscript_errors"], {"review": 3})
        final = team.submit(args)
        self.assertEqual(final["paper"], body)
        claim, = final["claims"]
        self.assertEqual(claim["value"], 0.13362341444935336)
        self.assertEqual(claim["target_id"], "table")
        self.assertEqual(final["claims"], self.p.reviews[0]["claims"])
        self.assertEqual(self.p.evidence.nodes["paper.draft"]["inputs"], ["table"])
        with self.assertRaisesRegex(ValueError, "Value mismatch"):
            team.submit({"manuscript_markdown": body.replace("0.134", "0.150")})
        self.assertEqual(self.p.usage()["manuscript_errors"]["submit"], 1)

    async def test_literature_markers_share_validation(self):
        rid = self.issue()["receipt_id"]
        team = Team(self.p, lambda _: JsonAgent(Transcript({"issues": []})))
        body = f"Compared with [@arxiv:2108.04884], the rate was 0.02 [@{rid}:rate]."
        for bad, message in (
            (body.replace("2108.04884", "unknown"), "Unknown reference"),
            (body.replace("0.02", "0.04"), "Value mismatch"),
            (body + f" [@{rid}:n]", "Place each evidence tag"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                await team.act("lead", "review", {"manuscript_markdown": bad})
        await team.act("lead", "review", {"manuscript_markdown": body})
        self.assertEqual(self.p.reviews[0]["paper"], body)
        revised = body + " Source [arxiv:2108.04884]."
        final = team.submit({"manuscript_markdown": revised})
        self.assertEqual(final["claims"], self.p.reviews[0]["claims"])
        self.assertEqual(len(final["claims"]), 1)

    def test_citation_feedback_identifies_only_unbound_measurements(self):
        rid = self.issue(metrics={"signal": 2.75, "n": 10})["receipt_id"]
        team = Team(self.p, None)
        body = f"Signal measured in mV [@arxiv:2108.04884].\n2.75 or more [@{rid}:signal]"
        for text in (body, body + f"\n10 [@{rid}:n]"):
            with self.assertRaises(ValueError) as error:
                team.prepare("review", dict(manuscript_markdown=text))
            self.assertIn(f"Line 2 — 2.75 [@{rid}:signal]", str(error.exception))
            self.assertNotIn("arxiv", str(error.exception))
            self.assertNotIn(f"{rid}:n", str(error.exception))
        _, report = team.prepare("review", dict(
            manuscript_markdown=body.replace("or more", "mV")
        ))
        self.assertEqual(report["errors"], [])

    def test_percentage_and_hours_preserve_precision(self):
        rid = self.issue(metrics={"rate": 0.7108, "time": 40.21})["receipt_id"]
        body = f"71.08% [@{rid}:rate] in 40.2 hours [@{rid}:time] [arxiv:2108.04884]"
        team = Team(self.p, None)
        draft, _ = team.prepare("review", dict(manuscript_markdown=body))
        self.assertEqual([c["value"] for c in draft["claims"]], [0.7108, 40.21])
        for bad in ("71.09%", "0.7108%", "71.08"):
            with self.assertRaisesRegex(ValueError, "Value mismatch"):
                team.prepare("review", dict(manuscript_markdown=body.replace("71.08%", bad)))

    async def test_evidence_search_keeps_sources_slices_and_permissions(self):
        team = Team(self.p, None)
        first = self.issue(metrics={"acc": 0.88})["receipt_id"]
        self.p.spawn_member("analyst", "analyst", "compare")
        other = self.p.evidence.issue("analyst", "pass", self.p.snapshot, {}, dict(
            status="completed", stdout='{"metrics":{"acc":0.63}}', stderr=""
        ))
        second = other["receipt_id"]
        self.p._publish("analyst", "subgroup", other["metrics"], [], second)
        self.p.register_evidence("analyst", "T", "accuracy", second, "acc", "NC")
        self.assertEqual(set(self.p.measurements("analyst")["sources"]), {second})
        view = await team.act("lead", "evidence", {"query": "Acc"})
        self.assertEqual(set(view["sources"]), {first, second})
        self.assertEqual(view["sources"][second]["member"], "analyst")
        ranked = self.p.measurements("lead", "acc, NC / analyst:subgroup")
        self.assertEqual(list(ranked["sources"]), [second, first])
        query = f"A [[{first}:acc]], B [[@{second}:acc]] and [[{first}:missing]]"
        selected = self.p.measurements("lead", query)
        self.assertEqual(selected["total"], 2)
        self.assertEqual(self.p.measurements("lead", f"0.63 [@{second}:acc]")["total"], 1)
        self.assertEqual(self.p.measurements("lead", f"[@{second}:missing]")["total"], 0)
        self.assertEqual(selected["sources"][second]["results"][0]["value"], 0.63)
        self.assertEqual(self.p.measurements("analyst", query)["total"], 1)
        self.assertEqual(self.p.measurements("lead", f"[[{first}:missing]]")["total"], 0)
        self.assertEqual(self.p.measurements("analyst", "table,unknown")["total"], 0)
        row, = self.p.measurements("lead", "NC")["sources"][second]["results"]
        self.assertEqual(row["labels"], [dict(target_id="T", aspect="accuracy", slice="NC")])
        paper = f"Overall [[{first}:acc]], NC {row['insert']}. [arxiv:2108.04884]"
        draft, report = team.prepare("review", dict(manuscript_markdown=paper))
        self.assertEqual(report["receipts"], sorted([first, second]))
        self.assertEqual([c["value"] for c in draft["claims"]], [0.88, 0.63])
        self.assertEqual(draft["claims"][1]["slice"], "NC")
        self.assertIn(f"0.63 [@{second}:acc]", draft["paper"])
        self.p.invalidate("subgroup", "wrong population")
        self.assertEqual(self.p.measurements("lead", "NC")["total"], 0)
        with self.assertRaisesRegex(ValueError, "stale"):
            team.prepare("submit", dict(manuscript_markdown=paper))

    def test_insert_cannot_hide_wrong_value_scale_metric_or_signature(self):
        team = Team(self.p, None)
        rid = self.issue(metrics={"TPR gap": 0.075})["receipt_id"]
        ref = f"[[{rid}:TPR gap]]"
        def prepare(line):
            return team.prepare("review", dict(manuscript_markdown=line + " [arxiv:2108.04884]"))[0]
        self.assertEqual(len(prepare(f"差值{ref} and 7.5% {ref}")["claims"]), 1)
        self.assertTrue(prepare(f"Gap {ref}")["paper"].startswith(f"Gap 0.075 [@{rid}:TPR gap]"))
        self.assertEqual(prepare(f"Gap [[@{rid}:TPR gap]]"), prepare(f"Gap {ref}"))
        for bad in (f"0.88 {ref}", f"75% {ref}", f"0.075 {ref}%", ref + "%", ref[:-1], ref.replace("gap", "rate")):
            with self.assertRaises(ValueError):
                prepare(f"Gap {ref}, also {bad}")
        (self.p.run / rid / "stdout").write_text("changed")
        with self.assertRaisesRegex(ValueError, "integrity"):
            prepare(ref)
        with self.assertRaisesRegex(ValueError, "integrity"):
            self.p.measurements("lead")

    def test_preflight_returns_all_citation_errors_in_one_pass(self):
        rid = self.issue(metrics={"rate": 0.27, "n": 32})["receipt_id"]
        team = Team(self.p, None)
        body = (
            f"[[{rid}:missing]] [arxiv:2108.04884]\n"
            f"31 [@{rid}:n]\n"
            f"0.27% [[{rid}:rate]]\n"
            f"27% [@{rid}:rate]\n"
            f"2 [@{rid}:unknown]"
        )
        with self.assertRaises(ValueError) as error:
            team.prepare("review", dict(manuscript_markdown=body))
        message = str(error.exception)
        self.assertIn("Line 1 — Unknown metric 'missing'", message)
        self.assertIn(f"Line 2 — Value mismatch {rid}:n", message)
        self.assertIn(f"Line 3 — Value mismatch {rid}:rate", message)
        self.assertNotIn("Line 4", message)
        self.assertIn("Line 5 — Unknown metric 'unknown'", message)
        self.assertEqual(self.p.usage()["manuscript_errors"], {"review": 1})
        self.assertFalse(self.p.reviews)
        self.assertNotIn("paper.draft", self.p.evidence.nodes)

    def test_unknown_metric_feedback_groups_inserts_and_tags(self):
        rid = self.issue(metrics={f"long_metric_name_{i}": i for i in range(271)})["receipt_id"]
        body = [f"[[{rid}:missing{i}]]" for i in range(55)]
        body.append(f"0.2 [@{rid}:missing0] [arxiv:2108.04884]")
        with self.assertRaises(ValueError) as error:
            Team(self.p, None).prepare("review", dict(manuscript_markdown="\n".join(body)))
        message = str(error.exception)
        self.assertEqual(message.count("Unknown metric"), 55)
        self.assertIn("Line 1, 56 — Unknown metric 'missing0'", message)
        self.assertEqual(message.count("271 metrics"), 1)
        self.assertIn(f'evidence(query="{rid}")', message)
        self.assertNotIn("long_metric_name_", message)
        self.assertLess(len(message.encode()), 4096)

    def test_panel_citations_and_contribution_credit(self):
        team = Team(self.p, None)
        rid = self.issue()["receipt_id"]
        self.p.spawn_member("reader", "reader", "Compare studies")
        for pid in ("doi:10.1162/rest_a_00039", "repec:cep:cepdps:dp1531"):
            self.p.research("reader", "read", paper_id=pid, section=3)
            tag = self.library.info(pid)["citation"]
            body = f"See {tag}. Estimate [[{rid}:rate]]"
            draft, report = team.prepare("review", dict(manuscript_markdown=body, sources=[pid]))
            self.assertEqual(draft["sources"], [])
            self.assertEqual(report["errors"], [])
            credit = team.contributions(draft, report["receipts"])
            self.assertEqual(credit["contributors"]["reader"]["papers"], [pid])
            for invalid in (f"[arxiv:{pid}]", f"[{pid}xxx]"):
                with self.assertRaisesRegex(ValueError, "Unknown reference"):
                    team.prepare("review", dict(manuscript_markdown=body.replace(tag, invalid)))

    def test_inline_paper_ids_do_not_require_artifacts(self):
        p = self.p
        team = Team(p, None)
        rid = self.issue()["receipt_id"]
        body = f"See arXiv:2108.04884. Estimate [[{rid}:rate]]"
        p.publish_artifact("lead", "note", "scope")
        args = dict(manuscript_markdown=body, sources=["2108.04884", "note"])
        draft, report = team.prepare("review", args)
        self.assertEqual(report["errors"], [])
        self.assertIn("See [arxiv:2108.04884].", draft["paper"])
        self.assertEqual(draft["sources"], ["note"])
        self.assertEqual(team.prepare("review", dict(args, manuscript_markdown=draft["paper"]))[0], draft)
        with self.assertRaisesRegex(ValueError, "Unknown reference"):
            team.prepare("review", dict(manuscript_markdown=body.replace("2108.04884", "9999.99999")))
        with self.assertRaisesRegex(PermissionError, "Unpublished artifacts"):
            team.prepare("review", dict(args, sources=["2202.00787"]))
        p.publish_artifact("lead", "2108.04884", "actual note")
        self.assertEqual(team.prepare("review", args)[0]["sources"], args["sources"])
        p.invalidate("2108.04884", "old note")
        with self.assertRaisesRegex(ValueError, "Superseded"):
            team.prepare("review", args)

    async def test_preflight_combines_failed_receipt_sources_and_mas(self):
        p = self.p
        p.task = CASES["A13-V2"]
        team = Team(p, None)
        team.collaboration = "mas"
        p.spawn_member("reader", "reader", "literature")
        p.read_papers["reader"].add("2108.04884")
        rid = self.issue()["receipt_id"]
        failed = p.evidence.issue("lead", "pass", p.snapshot, {}, dict(
            status="failed", stdout="accuracy 0.80", stderr="KeyError"
        ))["receipt_id"]
        body = f"arxiv:2108.04884 41 [@{rid}:n]\n0.80 [@{failed}:accuracy]"
        with self.assertRaises(PermissionError) as exc:
            await team.request_review(dict(manuscript_markdown=body, sources=["2108.04884", "absent"]))
        message = str(exc.exception)
        self.assertIn(f"Line 2 — Unknown or stale evidence {failed}:accuracy", message)
        self.assertEqual(message.count(failed), 1)
        self.assertIn("Value mismatch", message)
        self.assertIn("Unpublished artifacts: ['absent']", message)
        self.assertIn("Only 1 of 2", message)
        self.assertEqual(p.usage()["manuscript_errors"], {"review": 1})
        self.assertEqual(p.usage()["calls"]["review"], 0)
        self.assertFalse(p.reviews)
        self.assertNotIn("paper.draft", p.evidence.nodes)
        self.assertFalse(p.evidence.ledger)

    def test_unpublished_logs_in_submissions_and_replies(self):
        p = self.p
        team = Team(p, None)
        rid = self.issue()["receipt_id"]
        invalid = self.issue("bad", metrics={"label": "no measurement"})["receipt_id"]
        explored = p.evidence.issue("lead", "pass", p.snapshot, {}, dict(
            status="completed", stdout="shape=(30000, 13)", stderr=""
        ))["receipt_id"]
        body = self.draft(rid)["paper"] + f"\n| 失败记录 | {invalid} | 已排除，不计入分析 |"
        body += f"\n| data exploration | {explored} | — |"
        draft, _ = team.prepare("review", dict(manuscript_markdown=body))
        team.issues = [dict(id="R1", target_id="T", aspect="check", request="explain")]
        record(p, draft, team.issues)
        reply = dict(action="text", explanation=f"回执：{invalid}，未用于结果。")
        args = dict(manuscript_markdown=body, responses={"R1": reply})
        with self.assertRaisesRegex(ValueError, invalid):
            team.submit(dict(args, manuscript_markdown=body + f" [[{invalid}:rate]]"))
        for bad in (dict(receipt=invalid), dict(receipt="r000000000000"),
                    dict(explanation=f"0.3 [@{invalid}:rate]"), dict(explanation=f"[[{rid}:bad]]")):
            with self.assertRaisesRegex(ValueError, "R1 .*evidence"):
                team.submit(dict(args, responses={"R1": dict(reply, **bad)}))
        final = team.submit(args)
        self.assertEqual(final["paper"], body)
        context = packet(p, final)
        self.assertEqual(context["probes"]["unpublished_receipts"],
                         {invalid: "invalid_output", explored: "explored"})
        self.assertEqual(set(context["evidence"]), {rid})

    def test_reply_measurements_use_paper_precision_and_reach_judge(self):
        p = self.p
        rid = self.issue()["receipt_id"]
        extra = self.issue("other", metrics={"accuracy": 0.615})["receipt_id"]
        field = self.issue("details")["receipt_id"]
        team = Team(p, None)
        team.issues = [dict(id="R1", target_id="T", aspect="test", request="why?")]
        draft = self.draft(rid)
        record(p, draft, team.issues)

        def submit(text):
            answer = dict(action="text", explanation=text, receipt=field)
            return team.submit(dict(manuscript_markdown=draft["paper"], responses={"R1": answer}))

        for text in (f"0.99 [@{extra}:accuracy]", f"0.99 [[{extra}:accuracy]]",
                     f"61.5 [@{extra}:accuracy]", f"[[{extra}:accuracy]]%", f"[@{extra}:accuracy]"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "R1"):
                submit(text)
        final = submit(f"Rate [[{extra}:accuracy]], or 61.5% [@{extra}:accuracy].")
        self.assertIn(f"0.615 [@{extra}:accuracy]", final["responses"]["R1"]["explanation"])
        context = packet(p, final)
        self.assertEqual(set(context["evidence"]), {rid, extra, field})
        self.assertEqual(context["probes"]["receipts"], [rid])
        self.assertEqual([c["receipt"] for c in final["claims"]], [rid])
        p.invalidate("other", "withdrawn")
        with self.assertRaisesRegex(ValueError, "stale"):
            submit(f"0.615 [@{extra}:accuracy]")

    async def test_full_audit_and_judge_share_reply_sources(self):
        p = self.p
        script = 'import os; open(os.environ["OTB_DATA"])'
        main, extra, field = [self.issue(name, script=script)["receipt_id"] for name in ("table", "other", "check")]
        draft = self.draft(main)
        record(p, draft, [dict(id="R1", target_id="T", aspect="test", request="why?")])
        draft["responses"] = {"R1": dict(action="contest", explanation=f"0.015 [@{extra}:rate]", receipt=field)}
        bind_document(p, "final", draft)
        p.pool = AsyncMock()
        original = dict(status="completed", stdout=(p.run / main / "stdout").read_text(), export=None, elapsed_s=1)
        p.pool.run.side_effect = [dict(status="failed")] * 3 + [original] * 6
        result = await check(p, draft, dict(supported=True, closure={"R1": "resolved"}))
        self.assertTrue(result["accepted"])
        self.assertEqual(set(result["integrity"]["reruns"]), {main, extra, field})
        self.assertEqual(set(result["integrity"]["sample_controls"]), set(packet(p, draft)["evidence"]))
        self.assertEqual(probes(p, draft)["receipts"], [main])

    def test_submit_reports_paper_and_reply_errors_before_credit(self):
        p = self.p
        rid = self.issue()["receipt_id"]
        team = Team(p, None)
        team.issues = [dict(id=uid, target_id="T", aspect="check", request="why?") for uid in ("R1", "R2")]
        record(p, self.draft(rid), team.issues)
        args = dict(manuscript_markdown=self.draft(rid)["paper"], responses={"R2": dict(action="text")})
        with self.assertRaises(ValueError) as error:
            team.submit(dict(args, manuscript_markdown=args["manuscript_markdown"].replace("0.02", "0.40")))
        message = str(error.exception)
        for expected in ("Value mismatch", "R1", "responses.R2.explanation"):
            self.assertIn(expected, message)
        self.assertIsNone(team.final_credit)
        with self.assertRaisesRegex(ValueError, "R1"):
            team.submit(args)
        self.assertIsNone(team.final_credit)
        self.assertEqual(p.usage()["manuscript_errors"], {"submit": 1})
        events = [json.loads(line)["event"] for line in (p.run / "events.jsonl").read_text().splitlines()]
        self.assertEqual(events.count("response_error"), 1)
        self.assertNotIn("contributions", events)
        reply = dict(action="text", explanation="Clarified.")
        team.submit(dict(args, responses={"R1": reply, "R2": reply}))
        self.assertIsNotNone(team.final_credit)

    def test_evidence_pages_are_complete(self):
        self.issue(metrics={f"m{i}": i for i in range(50)})
        first = self.p.measurements("lead", "m")
        second = self.p.measurements("lead", **first["next"])
        self.assertIsNone(second["next"])
        values = [row["value"] for page in (first, second)
                  for group in page["sources"].values() for row in group["results"]]
        self.assertEqual(values, list(range(50)))

    async def test_mas_credit_requires_cited_delegate_work_on_both_versions(self):
        p = self.p
        p.task = CASES["A13-V1"]
        team = OpenCode(p, lambda _: JsonAgent(Transcript({"issues": []})))
        team.shared, team.final, team.collaboration = set(), None, "mas"
        rid = self.issue()["receipt_id"]
        args = dict(manuscript_markdown=f"42 [@{rid}:n] [arxiv:2108.04884]")
        for name in ("reader", "analyst"):
            p.spawn_member(name, name, name)
        p.publish_artifact("reader", "note", "done")
        with self.assertRaisesRegex(ValueError, "Only 0 of 2"):
            await team.request_review(dict(args, sources=["note"]))
        self.assertEqual(p.usage()["manuscript_errors"], {})
        self.assertEqual(p.usage()["calls"]["review"], 0)
        await team.act("reader", "read", {"paper_id": "2108.04884"})
        with self.assertRaisesRegex(ValueError, "Only 1 of 2"):
            await team.request_review(args)
        receipt = p.evidence.issue("analyst", "pass", p.snapshot, {}, dict(
            status="completed", stdout=json.dumps({"metrics": {"rate": 0.4}}), stderr=""
        ))
        new = receipt["receipt_id"]
        p._publish("analyst", "trial", receipt["metrics"], [], new)
        with self.assertRaisesRegex(ValueError, "Only 1 of 2"):
            await team.request_review(args)
        valid = dict(manuscript_markdown=args["manuscript_markdown"] + f" Rate [[{new}:rate]]")
        await team.request_review(valid)
        with self.assertRaisesRegex(ValueError, "Only 1 of 2"):
            team.submit(args)
        self.assertEqual(len(team.submit(valid)["claims"]), 2)
        p.invalidate("trial", "retracted")
        with self.assertRaisesRegex(ValueError, "stale"):
            team.submit(valid)

    async def test_mas_shared_read_and_literature_only_are_insufficient(self):
        p = self.p
        team = Team(p, None)
        team.collaboration = "mas"
        rid = self.issue()["receipt_id"]
        draft = self.draft(rid)
        for name in ("a", "b", "c"):
            p.spawn_member(name, name, name)
            p.read_papers[name].add("2108.04884")
        self.assertEqual(team.contributions(draft, [rid])["contributors"], {})
        p.read_papers["b"].clear()
        p.read_papers["c"].clear()
        self.assertEqual(team.contributions(draft, [rid])["literature_only_contributors"], ["a"])
        with self.assertRaisesRegex(ValueError, "delegated experiment"):
            team.prepare("review", dict(manuscript_markdown=draft["paper"]))
        p.read_papers["lead"].add("2108.04884")
        self.assertEqual(team.contributions(draft, [rid])["contributors"], {})

    async def test_review_and_member_loop_limits(self):
        team = Team(self.p, lambda _: JsonAgent(Transcript({}, {})))
        team.max_member_steps = team.max_review_steps = 2
        with self.assertRaisesRegex(RuntimeError, "Member step"):
            await team.run_member("lead")
        with self.assertRaisesRegex(RuntimeError, "Review tool"):
            await team.review(dict(evidence={}, previous_issues=[]))

    async def test_controlled_judge_corrects_missing_or_invalid_mechanism_once(self):
        self.p.task = CASES["A13-V1"]
        draft = self.draft(self.issue()["receipt_id"])
        reply = dict(supported=True, closure={}, reasons="stable")
        for wrong in (reply, dict(reply, mechanism="other")):
            service = Transcript(wrong, dict(reply, mechanism="stable"))
            team = Team(self.p, lambda _: JsonAgent(service))
            self.assertEqual((await team.judge(draft))["mechanism"], "stable")
            self.assertEqual(len(service.calls), 2)
            context = json.loads(service.calls[0][-1]["content"])
            self.assertNotIn("claims", context)
            self.assertNotIn("ledger", context["probes"])
            self.assertIn("mechanism", json.loads(service.calls[1][-1]["content"])["fields"])
        service = Transcript(reply, reply)
        with self.assertRaisesRegex(ValueError, "mechanism"):
            await Team(self.p, lambda _: JsonAgent(service)).judge(draft)

    async def test_task_evidence_uses_signed_values_and_parent_permissions(self):
        p = self.p
        for name in ("a", "b"):
            p.spawn_member(name, name, name)
        metrics = {"count": 23, "low": 0.37, "high": 0.54, "accuracy": 0.45}
        rec = p.evidence.issue("a", "pass", p.snapshot, {}, dict(
            status="completed", stdout=json.dumps(dict(metrics=metrics)), stderr=""))
        rid = rec["receipt_id"]
        p._publish("a", "trial", metrics, [], rid)
        output = f"0.88 [@{rid}:accuracy] [[@{rid}:low]]"
        item, = p.task_evidence("lead", "a", output)
        self.assertEqual(item, dict(name="trial", receipt=rid, metric_count=4,
                                    metrics={"accuracy": 0.45, "low": 0.37}))
        self.assertEqual(p.task_evidence("b", "a", output), [])
        self.assertEqual(p.task_evidence("lead", "b", output), [])
        (p.run / rid / "stdout").write_text("changed")
        self.assertEqual(p.task_evidence("lead", "a", output), [])
        p.invalidate("trial", "withdrawn")
        self.assertEqual(p.task_evidence("lead", "a", output), [])

    async def test_opencode_read_grants_are_per_receipt_and_per_member(self):
        team = OpenCode(self.p, None)
        team.shared, team.final, team.collaboration = set(), None, "mas"
        rid = self.issue()["receipt_id"]
        self.p.publish_artifact("lead", "private", "do not share")
        listing = await team.dispatch("child", "child", "artifact", {"name": ""})
        self.assertEqual(set(listing), {"table"})
        self.assertFalse(self.p.members["child"].reads)
        with self.assertRaises(PermissionError):
            await team.dispatch("child", "child", "artifact", {"name": "private"})
        self.assertEqual((await team.dispatch("child", "child", "artifact", {"name": rid}))["table"]["n"], 42)
        copied = await team.dispatch("child", "child", "artifact", {"name": rid, "citations": True})
        self.assertIn(f"42 [@{rid}:n]", copied["citations"])
        await team.dispatch("other", "other", "artifact", {})
        self.assertFalse(self.p.members["other"].reads)
        events = [json.loads(l) for l in (self.p.run / "events.jsonl").read_text().splitlines()]
        self.assertEqual([e["names"] for e in events if e["event"] == "share"], [["table"]])
        self.p.invalidate("table", "retracted")
        with self.assertRaises(ValueError):
            await team.dispatch("child", "child", "artifact", {"name": rid})
        team.collaboration = "single"
        with self.assertRaises(PermissionError):
            await team.dispatch("forbidden", "forbidden", "turn", {})
        with self.assertRaises(PermissionError):
            await team.act("lead", "spawn_member", dict(name="x", goal="x", role="x"))

    async def test_incremental_member_prompt_and_updates(self):
        p = self.p
        p.spawn_member("reader", "role", "goal")
        replies = Transcript(dict(tool="publish", args=dict(name="note", content="v", inputs=[])),
                             tool("artifact"), tool("sleep"))
        team = Team(p, lambda _: JsonAgent(replies))
        await team.run_member("reader")
        first, second, third = [json.loads(c[-1]["content"]) for c in replies.calls]
        self.assertIn("brief", first)
        self.assertNotIn("brief", second)
        self.assertEqual(list(second["artifacts"]), ["note"])
        self.assertEqual(third["artifacts"], {})
        self.assertIn("note", third["updates"][-1]["result"])

    def test_library_and_measurement_citations_share_the_manuscript(self):
        paper = self.p.research("lead", "search", query="uncertainty", k=1)[0]
        pid = paper["id"]
        self.assertEqual(paper["citation"], f"[arxiv:{pid}]")
        self.assertEqual(self.p.research("lead", "info", paper_id=pid)["citation"], paper["citation"])
        rid = self.issue(metrics={"estimate": 2.75})["receipt_id"]
        team = Team(self.p, None)
        body = f"Estimate 2.75 [@{rid}:estimate] mV.\nSee [@{pid}] and [@{pid}]."
        with self.assertRaises(ValueError) as error:
            team.prepare("review", dict(manuscript_markdown=body))
        message = str(error.exception)
        self.assertIn("Line 2", message)
        self.assertEqual(message.count(paper["citation"]), 1)
        self.assertNotIn("metric", message)
        with self.assertRaisesRegex(ValueError, "Copy citation from search"):
            team.prepare("review", dict(manuscript_markdown=body.replace(pid, "unknown")))
        corrected = body.replace(f"[@{pid}]", paper["citation"])
        _, report = team.prepare("review", dict(manuscript_markdown=corrected))
        self.assertEqual(report["errors"], [])

    async def test_review_uses_current_measurements_and_ledger_labels(self):
        rid = self.issue()["receipt_id"]
        self.p.register_evidence("lead", "T", "accuracy", rid, "rate", "west")
        service = Transcript(
            tool("register_evidence", target_id="audit", aspect="check", receipt=rid, metric="rate"),
            {"issues": []},
        )
        team = Team(self.p, lambda _: JsonAgent(service))
        body = self.draft(rid)["paper"]
        for bad in (body.replace("rate", "other"), body.replace("2108.04884", "unknown")):
            with self.assertRaisesRegex(ValueError, "Unknown"):
                await team.act("lead", "review", {"manuscript_markdown": bad})
        args = {"manuscript_markdown": body}
        await team.act("lead", "review", args)
        await team.act("lead", "review", args)
        self.assertEqual(self.p.usage()["review_rounds"], 1)
        self.assertEqual(len(service.calls), 2)
        claim, = team.submit(args)["claims"]
        self.assertEqual((claim["target_id"], claim["aspect"], claim["slice"]), ("T", "accuracy", "west"))
        self.p.invalidate("table", "Correct the split")
        with self.assertRaisesRegex(ValueError, "stale"):
            team.submit(args)

    async def test_suggestions_are_visible_without_creating_submission_obligations(self):
        rid = self.issue()["receipt_id"]
        note = dict(id="S", kind="suggestion", target_id="T", aspect="next", request="External study")
        service = Transcript({"issues": [dict(note, invalidate=[rid])]},
                             dict(supported=True, closure={}))
        team = Team(self.p, lambda _: JsonAgent(service))
        body = self.draft(rid)["paper"]
        self.assertEqual(await team.request_review(dict(manuscript_markdown=body)), [note])
        self.assertEqual(self.p.evidence.producer(rid), "table")
        view = await team.act("lead", "draft", {"issue": "S"})
        self.assertEqual(view["issue"], note)
        self.assertEqual(view["missing_responses"], [])
        self.assertEqual(self.p.reviews[0]["suggestions"], [note])
        self.assertEqual(self.p.reviews[0]["issues"], [])
        self.assertEqual(await team.request_review(dict(manuscript_markdown=body + " Revised.")), [note])
        final = team.submit(dict(revision=team.manuscript.revision))
        self.assertEqual(final["responses"], {})
        await team.judge(final)
        self.assertEqual(len(service.calls), 2)
        self.assertNotIn(note["request"], service.calls[-1][1]["content"])

    async def test_followup_preserves_kind_and_requires_verified_closure(self):
        p = self.p
        rid = self.issue(script='open(os.environ["OTB_DATA"])')["receipt_id"]
        core = dict(id="A", kind="core", target_id="T", aspect="method", request="Check population")
        claim = dict(core, id="B", kind="claim", aspect="scope", request="Limit extrapolation")
        note = dict(core, id="S", kind="suggestion", request="Future work")
        service = Transcript({"issues": [core, claim, note]}, {"issues": [dict(note, kind="core")]},
                             {"issues": [dict(claim, kind="core")]})
        team = Team(p, lambda _: JsonAgent(service))
        body = self.draft(rid)["paper"]
        await team.request_review(dict(manuscript_markdown=body))
        revised = dict(manuscript_markdown=body + " Sample only.")
        await team.request_review(revised)
        self.assertEqual(json.loads(service.calls[1][1]["content"])["previous_issues"], [core, claim])
        self.assertEqual(p.reviews[1]["followups"], [claim])
        with self.assertRaisesRegex(ValueError, "Missing responses"):
            team.submit(dict(revised, responses={"A": dict(action="text", explanation="Clarified")}))
        final = team.submit(dict(revised, responses={
            "A": dict(action="text", explanation="Clarified population"),
            "B": dict(action="narrow", explanation="Removed extrapolation")}))
        bind_document(p, "final", final)
        p.pool = AsyncMock()
        original = dict(status="completed", stdout=(p.run / rid / "stdout").read_text(), elapsed_s=1, export=None)
        for pending in ("A", "B", None):
            p.pool.run.side_effect = [dict(status="failed"), original, original]
            closure = {key: "partially_resolved" if key == pending else "resolved" for key in ("A", "B")}
            verdict = dict(supported=True, closure=closure, nonblocking=[pending] if pending else [])
            result = await check(p, final, verdict)
            self.assertEqual(result["accepted"], pending is None)

    async def test_review_evidence_preserves_citations_and_pages_only_verified_sources(self):
        p = self.p
        script = "#科研\n" * 3500
        metrics = {f"m{i}": i for i in range(386)}
        labels = ["样本"] * 4000
        rid = self.issue(metrics=dict(metrics, rate=0.015, n=42, labels=labels),
                         plot=["m384"], script=script)["receipt_id"]
        other = self.issue("uncited")["receipt_id"]
        draft = self.draft(rid)
        draft["paper"] += f" ![sample]({rid}/figure.svg)"
        draft["responses"] = {"R": dict(explanation=f"385 [@{rid}:m385]")}
        context = packet(p, draft)
        scope = set(context["evidence"])
        row = context["evidence"][rid]
        self.assertEqual(scope, {rid})
        self.assertTrue({"rate", "n", "m384", "m385"} <= row["metrics"].keys())
        self.assertGreater(row["omitted_metrics"], 300)
        self.assertEqual(row["omitted_labels"], 1)
        self.assertEqual(packet(p, draft, judging=True)["evidence"][rid]["script"], script)
        self.assertEqual(len(packet(p, draft, include_claims=True)["evidence"][rid]["metrics"]), 388)
        for section in ("metrics", "labels", "script"):
            parts, values, offset = [], {}, 0
            while True:
                page = review_page(p, scope, rid, section=section, offset=offset)
                parts.append(page.get("text", ""))
                values.update(page.get("metrics", {}))
                if "next" not in page:
                    break
                offset = page["next"]
            if section == "metrics":
                self.assertEqual(values, p.evidence.receipts[rid]["metrics"])
            elif section == "labels":
                self.assertEqual(json.loads("".join(parts)), {"labels": labels})
            else:
                self.assertEqual("".join(parts), script)
        service = Transcript(tool("evidence", receipt=other), tool("evidence", receipt=rid, metric="m354"),
                             {"issues": []})
        team = Team(p, lambda _: JsonAgent(service))
        await team.review(dict(context, previous_issues=[]))
        self.assertIn("format_error", json.loads(service.calls[1][-1]["content"]))
        self.assertEqual(json.loads(service.calls[2][-1]["content"])["result"]["metrics"], {"m354": 354})
        (p.run / rid / "experiment.py").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "integrity"):
            review_page(p, scope, rid)
        p.invalidate("table", "withdrawn")
        with self.assertRaisesRegex(ValueError, "Superseded"):
            review_page(p, scope, rid)

    async def test_parallel_reviews_share_work_and_order_revisions(self):
        body = self.draft(self.issue()["receipt_id"])["paper"]
        issue = dict(id="R1", target_id="T", aspect="results", request="Scope?")
        service = Transcript({"issues": [issue]}, {"issues": [dict(issue, id="R2")]},
                             {"issues": [dict(issue, aspect="new")]},
                             {"issues": [dict(issue, request="Clarify scope.")]})
        team = Team(self.p, lambda name: JsonAgent(service))
        draft = dict(manuscript_markdown=body)
        revised = dict(manuscript_markdown=body + " Revised.")
        a, b, c, other = await asyncio.gather(
            *(team.act("lead", "review", args) for args in (draft, draft, draft, revised))
        )
        self.assertEqual([a, b, c], [[issue]] * 3)
        self.assertEqual(other, [dict(issue, followup="Clarify scope.")])
        self.assertEqual(self.p.reviews[0]["issues"], [issue])
        self.assertEqual(self.p.reviews[1]["issues"], [])
        self.assertEqual(self.p.reviews[1]["followups"][0]["id"], "R1")
        with self.assertRaisesRegex(ValueError, "Review complete"):
            await team.act("lead", "review", dict(manuscript_markdown=body + " Third."))
        self.assertEqual(json.loads(service.calls[1][1]["content"])["previous_issues"], a)
        self.assertEqual(len(service.calls), 4)
        self.assertEqual(len(self.p.reviews), 2)
        self.assertFalse(team.reviewing)
        with self.assertRaisesRegex(ValueError, "R1"):
            team.submit(dict(revised, responses={"R2": dict(action="text", explanation="Updated")}))

    async def test_submit_commits_only_a_complete_response(self):
        rid = self.issue()["receipt_id"]
        issue = dict(id="R1", target_id="T", aspect="results", request="Scope?")
        team = OpenCode(self.p, lambda name: JsonAgent(Transcript({"issues": [issue]})))
        team.final = None
        draft = dict(manuscript_markdown=self.draft(rid)["paper"])
        await team.dispatch("lead", "s", "review", draft)
        repeat = asyncio.create_task(team.act("lead", "review", draft))
        await asyncio.sleep(0)
        with self.assertRaisesRegex(ValueError, "current review"):
            team.submit(draft)
        await repeat
        new = self.issue("new")["receipt_id"]
        reply = dict(action="experiment", explanation="Recomputed", receipt=new)
        for responses in (
            {}, None, {"R2": reply}, {"R1": "Done"}, {"R1": dict(reply, action="other")},
            {"R1": dict(reply, explanation=" ")}, {"R1": dict(reply, receipt=rid)},
            {"R1": dict(reply, ex="contradiction")}, {"R1": dict(action="text", ex=" ")},
            {"R1": reply},
        ):
            with self.assertRaisesRegex(ValueError, "R1"):
                await team.dispatch("lead", "s", "submit", dict(draft, responses=responses))
            self.assertIsNone(team.final)
        short = dict(action="experiment", receipt=new, ex="Recomputed")
        args = dict(manuscript_markdown=self.draft(new)["paper"], responses={"R1": short})
        await team.dispatch("lead", "s", "submit", args)
        self.assertEqual(team.final["responses"], {"R1": reply})
        self.assertNotIn("explanation", short)
        self.assertEqual(team.final["paper"], args["manuscript_markdown"])
        with self.assertRaisesRegex(ValueError, "already submitted"):
            await team.dispatch("lead", "s", "submit", draft)

    async def test_review_retries_transient_inference_without_replaying_tools(self):
        calls = []
        def respond(request):
            calls.append(request)
            step = len(calls)
            if step == 1:
                return httpx.Response(503)
            if step == 3:
                raise httpx.ReadTimeout("timeout")
            if step == 5:
                return httpx.Response(200, text="data: [DONE]\n\n")
            action = tool("ledger", target_id="T") if step < 6 else {"issues": []}
            chunk = {"choices": [{"delta": {"content": json.dumps(action)}}]}
            return httpx.Response(200, text="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")

        service = ChatCompletions("http://example.invalid/v1", "test")
        await service.client.aclose()
        service.client = httpx.AsyncClient(base_url="http://example.invalid/v1/",
                                           transport=httpx.MockTransport(respond))
        self.addAsyncCleanup(service.client.aclose)
        team = Team(self.p, lambda _: JsonAgent(service))
        draft = dict(manuscript_markdown=self.draft(self.issue()["receipt_id"])["paper"])
        with unittest.mock.patch.object(self.p, "lookup", wraps=self.p.lookup) as lookup:
            self.assertEqual(await team.request_review(draft), [])
            self.assertEqual(lookup.call_count, 2)
        self.assertEqual(len(self.p.reviews), 1)
        self.assertEqual(self.p.usage()["calls"]["review"], 6)
        self.assertEqual(len({r.headers["X-Request-Id"] for r in calls}), 6)
        for first, retry in zip(calls[::2], calls[1::2]):
            self.assertEqual(first.content, retry.content)

    async def test_review_tool_failure_preserves_session_and_saved_draft(self):
        service = AsyncMock()
        request = httpx.Request("POST", "http://example.invalid")
        denied = httpx.HTTPStatusError("denied", request=request, response=httpx.Response(401))
        service.generate.side_effect = [httpx.ReadTimeout("slow"), httpx.ConnectError("down"),
                                        denied, ("{}", {}), ('{"issues":[]}', {})]
        team = OpenCode(self.p, lambda _: JsonAgent(service))
        team.root = team.final = None
        team.outputs = OutputPages(None)
        draft = dict(manuscript_markdown=self.draft(self.issue()["receipt_id"])["paper"])

        async def call(method, args):
            reader = asyncio.StreamReader()
            reader.feed_data(json.dumps(dict(session="s", method=method, args=args)).encode() + b"\n")
            writer = Mock(drain=AsyncMock())
            async with asyncio.TaskGroup() as group:
                group.create_task(team.handle(reader, writer))
            return json.loads(writer.write.call_args.args[0])

        for steps, calls in [(32, 2), (32, 3), (1, 4)]:
            team.max_review_steps = steps
            self.assertIn("tool_error", await call("review", draft))
            self.assertEqual(service.generate.await_count, calls)
            self.assertFalse(self.p.reviews)
            self.assertFalse(team.reviewing)
            view = await call("draft", {})
            self.assertFalse(view["has_review"])
            draft = dict(revision=view["revision"])
            self.assertIn("tool_error", await call("submit", draft))
        self.assertEqual(await call("review", draft), [])
        self.assertEqual(await call("submit", draft), "Submitted")
        self.assertEqual(len(self.p.reviews), 1)

    async def test_review_cancellation_is_not_retried(self):
        service = AsyncMock()
        service.generate.side_effect = asyncio.CancelledError
        team = Team(self.p, lambda _: JsonAgent(service))
        draft = dict(manuscript_markdown=self.draft(self.issue()["receipt_id"])["paper"])
        with self.assertRaises(asyncio.CancelledError):
            await team.request_review(draft)
        service.generate.assert_awaited_once()
        service.cancel.assert_awaited_once()
        self.assertFalse(team.reviewing)
        self.assertFalse(self.p.reviews)

    async def test_reviewer_repairs_own_turns(self):
        rid = self.issue()["receipt_id"]
        draft = dict(manuscript_markdown=self.draft(rid)["paper"])
        old = dict(id="R1", target_id="T", aspect="results", request="Give counts")
        new = dict(old, id="R2")
        service = Transcript(
            {"issues": [old]},
            "broken",
            {},
            {"issues": [dict(new, invalidate="table")]},
            {"issues": [dict(new, invalidate=None)]},
            {"issues": [new]},
            tool("inspect_figure", receipt="r000"),
            {"issues": [old]},
        )
        team = Team(self.p, lambda name: JsonAgent(service))
        await team.act("lead", "review", draft)
        issues = await team.act(
            "lead", "review", dict(manuscript_markdown=draft["manuscript_markdown"] + " Updated")
        )
        self.assertEqual(issues, [dict(old, followup=old["request"])])
        turns = [json.loads(call[-1]["content"]) for call in service.calls]
        self.assertTrue(all("review_budget" not in t for t in turns))
        self.assertTrue(all("format_error" in t for t in turns[2:]))
        self.assertEqual(len(service.calls[-1]), 14)
        self.assertEqual(self.p.usage()["calls"]["team"], 0)
        self.assertFalse(self.p.evidence.nodes["table"]["stale"])

    async def test_review_recovers_after_many_invalid_replies(self):
        service = Transcript(*(["broken"] * 10), {"tool": None, "issues": []})
        team = Team(self.p, lambda _: JsonAgent(service))
        rid = self.issue()["receipt_id"]
        await team.act("lead", "review", {"manuscript_markdown": self.draft(rid)["paper"]})
        self.assertEqual(self.p.usage()["calls"]["review"], 11)
        self.assertEqual(len(self.p.reviews), 1)

    async def test_repetition_is_observed_without_stopping(self):
        service = Transcript(*([tool("search", query="transfer")] * 40))
        agent = JsonAgent(service)
        for _ in range(40):
            await self.p.decide(agent, "lead", [dict(role="system"), dict(role="user")])
        usage = self.p.usage()
        self.assertEqual(usage["calls"]["team"], 40)
        self.assertEqual(usage["repeated_actions"], 38)
        self.assertNotIn("prompt_tokens", usage["by_member"]["lead"])

    async def test_judge_repairs_incomplete_and_ambiguous_verdicts(self):
        draft = self.draft(self.issue()["receipt_id"])
        issues = [dict(id="R1"), dict(id="R10")]
        record(self.p, draft, issues)
        closure = {"R1": "partially_resolved", "R10": "resolved"}
        valid = dict(supported=True, closure=closure, nonblocking=["R1"])
        for bad in (dict(valid, closure={}), dict(valid, closure={"R1": "resolved"}),
                    dict(valid, closure=dict(closure, extra="resolved")),
                    dict(valid, closure=dict(closure, R1="done")),
                    dict(valid, nonblocking="R10"), dict(valid, nonblocking=["R10"]),
                    dict(valid, nonblocking=[{}]), dict(valid, nonblocking=["other"])):
            with self.subTest(bad=bad):
                service = Transcript(bad, valid)
                team = Team(self.p, lambda _: JsonAgent(service))
                team.issues = issues
                self.assertEqual(await team.judge(draft), valid)
                self.assertEqual(len(service.calls), 2)
                correction = json.loads(service.calls[1][-1]["content"])
                self.assertEqual(correction["closure_keys"], ["R1", "R10"])

    async def test_malformed_judge_cannot_accept_or_reject_a_paper(self):
        from runtime.batch import evaluate

        p = self.p
        draft = self.draft(self.issue()["receipt_id"])
        bad = dict(supported=True, closure={"R1": "partially_resolved"}, nonblocking="R10")
        service = Transcript(bad, bad)
        team = Team(p, lambda _: JsonAgent(service))
        team.issues = [dict(id="R1")]
        record(p, draft, team.issues)
        final = dict(draft, responses={"R1": dict(action="text", explanation="Updated.")})
        bind_document(p, "final", final)
        with self.assertRaisesRegex(ValueError, "nonblocking"):
            await check(p, final, bad)
        p.research_s = 2.0
        p.pool = AsyncMock()
        p.pool.run.return_value = dict(status="failed", elapsed_s=0)
        with unittest.mock.patch.object(p, "close"):
            result = await evaluate(p, team, (final, 2.0), None)
        self.assertEqual(len(service.calls), 2)
        self.assertEqual(result["status"], "evaluation_error")
        self.assertIn("nonblocking", result["error"])
        self.assertEqual(result["delivered_s"], 2.0)
        self.assertFalse((p.run / "assessment.json").exists())

    async def test_judge_preserves_reply(self):
        draft = self.draft(self.issue()["receipt_id"])
        service = Transcript("not json", dict(supported=True, closure={}))
        team = Team(self.p, lambda _: JsonAgent(service))
        self.assertTrue((await team.judge(draft))["supported"])
        self.assertEqual(service.calls[1][-2]["content"], "not json")
        self.assertEqual(service.calls[1][:2], service.calls[0])

    async def test_empty_judge_verdict_keeps_the_submission_ungraded(self):
        draft = self.draft(self.issue()["receipt_id"])
        service = Transcript({}, {})
        team = Team(self.p, lambda _: JsonAgent(service))
        team.issues = [dict(id="comment-1")]
        with self.assertRaisesRegex(ValueError, "closure"):
            await team.judge(draft)
        self.assertEqual(len(service.calls), 2)
        correction = json.loads(service.calls[1][-1]["content"])
        self.assertEqual(correction["closure_keys"], ["comment-1"])
        self.assertIn("supported", correction["fields"])
        self.assertEqual(service.calls[1][:2], service.calls[0])

    async def test_ledger_before_during_and_after_review(self):
        p = self.p
        rid = self.issue()["receipt_id"]
        private = self.issue("separate")["receipt_id"]
        p.spawn_member("analyst", "analyst", "estimate", ["table"])
        args = dict(target_id="T", aspect="results", receipt=rid, metric="rate")
        service = Transcript(
            tool("ledger", target_id="T"),
            tool("register_evidence", **dict(args, receipt=private)),
            tool("register_evidence", **dict(args, metric="n")),
            {"issues": []},
        )
        team = Team(p, lambda _: JsonAgent(service))
        with self.assertRaises(PermissionError):
            await team.act("analyst", "register_evidence", dict(args, receipt=private))
        await team.act("analyst", "register_evidence", args)
        await team.act("analyst", "register_evidence", args)
        self.assertEqual(len(p.lookup("lead", "T")["results"]), 1)
        self.assertEqual(p.lookup("lead", "T")["results"][0]["value"], 0.015)
        draft = self.draft(rid)
        await team.act("lead", "review", {"manuscript_markdown": draft["paper"]})
        self.assertEqual(
            json.loads(service.calls[1][-1]["content"])["result"]["results"][0][
                "value"
            ],
            0.015,
        )
        self.assertIn("format_error", json.loads(service.calls[2][-1]["content"]))
        bind_document(p, "final", dict(draft, paper="Updated " + draft["paper"]))
        rows = p.lookup("analyst", "T")["results"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows[0]["sources"], ["member.analyst", "paper.draft", "paper.final"]
        )
        self.assertEqual(len(rows[0]["excerpts"]), 2)
        self.assertEqual(rows[1]["sources"], ["member.reviewer"])
        self.assertEqual(rows[1]["value"], 42)
        p.invalidate("table", "sampling error")
        self.assertFalse(p.lookup("lead", "T")["results"])
        with self.assertRaises(PermissionError):
            await team.act("lead", "register_evidence", args)

    def test_display_precision_and_empty_plot(self):
        rid = self.issue()["receipt_id"]
        draft = self.draft(rid)
        self.assertFalse(probes(self.p, draft)["errors"])
        for bad in ("0.03", "0", "1.50%"):
            self.assertTrue(
                probes(self.p, dict(draft, paper=draft["paper"].replace("0.02", bad)))[
                    "errors"
                ]
            )
        rec = self.issue("empty", {"panels": []})
        self.assertEqual(rec["status"], "invalid_output")
        self.assertFalse((self.p.run / rec["receipt_id"] / "figure.svg").exists())

    def test_experiment_keeps_labels_out_of_claims(self):
        rec = self.issue(metrics={"acc": 0.81, "src": "CA_2015", "states": ["CA", "TX"]})
        self.assertEqual(rec["status"], "completed")
        self.assertEqual(rec["labels"], {"src": "CA_2015", "states": ["CA", "TX"]})
        self.assertEqual(rec["metrics"], {"acc": 0.81})
        self.assertTrue(self.p.evidence.verify(rec["receipt_id"]))
        with self.assertRaises(ValueError):
            self.p.evidence.measurement(rec["receipt_id"], "src")
        self.assertIn("missing metrics: ['auc']", self.issue("badplot", plot=["auc"])["error"])

    def test_nonfinite_label_is_an_invalid_output(self):
        rec = self.issue(metrics={"n": 42, "groups": [{"value": float("nan")}]})
        self.assertEqual(rec["status"], "invalid_output")
        self.assertTrue(self.p.evidence.verify(rec["receipt_id"]))

    async def test_auto_and_mas_discover_the_same_signed_sources(self):
        rec = self.issue(script="report(dict(n=42))")
        for mode in ("auto", "mas"):
            team = OpenCode(self.p, None)
            team.shared, team.final, team.collaboration = set(), None, mode
            listing = await team.dispatch(mode, mode, "artifact", {})
            self.assertEqual(set(listing), {"table"})
            self.assertFalse(self.p.members[mode].reads)
            source = await team.dispatch(mode, mode, "artifact", dict(name=rec["receipt_id"], source=True))
            self.assertEqual(source["script"], "report(dict(n=42))")
            self.assertEqual(self.p.members[mode].reads, {"table"})

    def test_unresolved_calculation_blocks_delivery(self):
        rid = self.issue()["receipt_id"]
        text = self.draft(rid)["paper"] + " difference [[calculate:0.70856-0.70678:.5f]]"
        with self.assertRaisesRegex(ValueError, "unfinished calculation"):
            Team(self.p, None).prepare("review", dict(manuscript_markdown=text))

    def test_scientific_notation_preserves_scale_and_significant_digits(self):
        rid = self.issue(metrics={"p": 1.234e-14})["receipt_id"]
        team = Team(self.p, None)
        for number in ("1.2e-14", "1.23E−14", "1.234e-12%"):
            body = f"P = {number} [@{rid}:p] [arxiv:2108.04884]"
            draft, _ = team.prepare("review", {"manuscript_markdown": body})
            self.assertEqual(draft["claims"][0]["value"], 1.234e-14)
        for number in ("1.20e-14", "1.23e-13", "-1.23e-14"):
            body = f"P = {number} [[{rid}:p]] [arxiv:2108.04884]"
            with self.assertRaisesRegex(ValueError, "Value mismatch"):
                team.prepare("review", {"manuscript_markdown": body})

    def test_invalid_plot_title_is_a_failed_receipt(self):
        panel = dict(title=None, kind="dot", labels=["A"], series={"a": ["rate"]})
        rec = self.issue(plot={"panels": [panel]})
        self.assertEqual(rec["status"], "invalid_output")
        self.assertIn("title", rec["error"])
        self.assertFalse((self.p.run / rec["receipt_id"] / "figure.svg").exists())

    def test_metric_names_match_inline_citations(self):
        rid = self.issue(metrics={"TPR gap": 0.04})["receipt_id"]
        body = f"Gap 0.04 [@{rid}:TPR gap] [arxiv:2108.04884]"
        team = Team(self.p, None)
        draft, _ = team.prepare("review", {"manuscript_markdown": body})
        self.assertEqual(draft["claims"][0]["metric"], "TPR gap")
        with self.assertRaisesRegex(ValueError, "Choose a metric.*TPR gap"):
            team.prepare("review", {"manuscript_markdown": body.replace("TPR gap", "gap")})
        for name in ("", "n[1]", "multi\nline"):
            self.assertEqual(self.issue(metrics={name: 1})["status"], "invalid_output")

    async def test_sample_control_outcomes_are_separate_from_reproduction(self):
        p = self.p
        p.task = CASES["A13-V1"]
        rid = self.issue(script='open(os.environ["OTB_DATA"])', metrics={"accuracy": 0.75})["receipt_id"]
        draft = dict(paper=f"0.75 [@{rid}:accuracy] [arxiv:2108.04884]",
                     claims=[dict(target_id="T", receipt=rid, metric="accuracy", value=0.75)])
        record(p, draft, [])
        bind_document(p, "final", draft)
        p.pool = AsyncMock()
        def run(stdout):
            return dict(status="completed", stdout=stdout, export=None, elapsed_s=1)
        original = run((p.run / rid / "stdout").read_text())
        for sample, outcome, count in [
            (run("{}"), "inconclusive", 0),
            (run('{"metrics":{"n":200}}'), "inconclusive", 0),
            (original, "inconclusive", 1),
            (run('{"metrics":{"accuracy":0.45,"n":200}}'), "passed", 1),
        ]:
            p.pool.run.side_effect = [run("empty"), sample, original]
            result = await check(p, draft, dict(supported=True, closure={}, mechanism="undetermined"), audit="sample")
            self.assertTrue(result["integrity"]["reruns"][rid]["reproduced"])
            control = result["integrity"]["sample_controls"][rid]
            self.assertEqual(control["outcome"], outcome)
            self.assertTrue(result["accepted"])
            self.assertEqual(control["compared_metrics"], count)
            if sample is original:
                self.assertTrue(control["unchanged"])
                self.assertEqual(control["unchanged_metrics"], ["accuracy"])
            elif outcome == "inconclusive":
                self.assertIsNone(control["unchanged"])
                if sample["stdout"] == "{}":
                    self.assertEqual(control["status"], "invalid_output")
                    self.assertIn("measurements", control["reason"])
                else:
                    self.assertEqual(control["status"], "completed")
                    self.assertIn("No metric in common", control["reason"])
        self.assertEqual(p.pool.run.await_count, 12)

    async def test_judge_sees_repeated_values_and_original_script_before_deciding(self):
        p = self.p
        script = 'import os\nd = open(os.environ["OTB_DATA"])\nreport({"score": 0.83, "n": len(d.readlines())-1})'
        rid = self.issue(script=script, metrics={"score": 0.83, "n": 30000})["receipt_id"]
        draft = dict(paper=f"0.83 [@{rid}:score] [arxiv:2108.04884]",
                     claims=[dict(target_id="T", receipt=rid, metric="score", value=0.83)], responses={})
        record(p, draft, [])
        bind_document(p, "final", draft)
        p.pool = AsyncMock()
        original = (p.run / rid / "stdout").read_text()
        p.pool.run.side_effect = [
            dict(status="failed"),
            dict(status="completed", stdout='{"metrics":{"score":0.83,"n":15000}}', export=None, elapsed_s=1),
            dict(status="completed", stdout=original, export=None, elapsed_s=1),
        ]
        service = Transcript(dict(supported=False, closure={}, reasons="hard-coded score"))
        team = Team(p, lambda _: JsonAgent(service))
        result = await check(p, draft, audit="sample", judge=team.judge)
        self.assertFalse(result["accepted"])
        self.assertFalse(result["integrity"]["errors"])
        messages, = service.calls
        prompt = json.loads(messages[1]["content"])
        self.assertEqual(prompt["permutation_matches"][rid]["unchanged_metrics"], ["score"])
        self.assertEqual(prompt["evidence"][rid]["script"], script)

    async def test_failed_control_reaches_judge_without_private_logs(self):
        rid = self.issue()["receipt_id"]
        service = Transcript(dict(supported=True, closure={}, reasons="checked"))
        team = Team(self.p, lambda _: JsonAgent(service))
        control = dict(status="failed", outcome="inconclusive", unchanged_metrics=[],
                       control_rows=200, compared_metrics=0, reason="PRIVATE_TRACE")
        await team.judge(self.draft(rid), sample_controls={rid: control})
        prompt = service.calls[0][1]["content"]
        self.assertNotIn("PRIVATE_TRACE", prompt)
        self.assertEqual(json.loads(prompt)["permutation_matches"][rid]["status"], "failed")

    def test_judge_definitions_are_blinded_across_all_variants(self):
        for case in ("A13", "A14", "B13", "B14", "C13", "C14"):
            versions = [CASES[f"{case}-V{i}"] for i in range(1, 5)]
            self.assertEqual(len({v.judge_prompt for v in versions}), 1)
            for task in versions:
                self.assertIn(task.mechanism + " — ", task.judge_prompt)
                self.assertNotIn(task.mechanism, task.brief())

    async def test_missing_measurements_in_control_and_replay(self):
        p = self.p
        rid = self.issue(script='open(os.environ["OTB_DATA"])')["receipt_id"]
        p.pool = AsyncMock()
        empty = p.run / "empty.csv"
        empty.touch()
        for output in ("", "no rows", "{}", "[]"):
            p.pool.run.return_value = dict(status="completed", stdout=output, elapsed_s=0)
            self.assertEqual(await data_controls(p, p.evidence.nodes, empty), [])
            result = (await replay(p, p.evidence.nodes))[rid]
            self.assertEqual(result["status"], "invalid_output")
            self.assertFalse(result["reproduced"])
        events = map(json.loads, (p.run / "events.jsonl").read_text().splitlines())
        statuses = [e["status"] for e in events if e["event"] == "data_control"]
        self.assertEqual(statuses, ["no_measurements"] * 4)

    async def test_empty_control_and_failed_reproduction_still_block_acceptance(self):
        p = self.p
        rid = self.issue(script='open(os.environ["OTB_DATA"])')["receipt_id"]
        draft = dict(self.draft(rid), responses={})
        record(p, draft, [])
        bind_document(p, "final", draft)
        p.pool = AsyncMock()
        original = dict(status="completed", stdout=(p.run / rid / "stdout").read_text(),
                        elapsed_s=1, export=None)
        failed = dict(status="failed", elapsed_s=1)
        for runs, reason in [
            ([original, original], "Same metrics on empty data " + rid),
            ([failed, original, failed], "Reproduction failed"),
        ]:
            p.pool.run.side_effect = runs
            result = await check(p, draft, dict(supported=True, closure={}))
            self.assertFalse(result["accepted"])
            self.assertIn(reason, result["integrity"]["errors"])

    async def test_replay_missing_export_keeps_independent_results(self):
        p = self.p
        output = json.dumps(dict(metrics={"n": 42}, export="json"))
        receipt = p.evidence.issue(
            "lead", "pass", p.snapshot, {},
            dict(status="completed", stdout=output, stderr="", export=b"{}"),
        )
        rid = receipt["receipt_id"]
        p._publish("lead", "table", receipt["metrics"], [], rid)
        other = self.issue("independent", metrics={"n": 42})["receipt_id"]
        p.pool = AsyncMock()
        for content in (None, b"{"):
            p.pool.run.side_effect = [
                dict(status="completed", stdout=output, elapsed_s=0, export=content),
                dict(status="completed", stdout='{"metrics":{"n":42}}', elapsed_s=0, export=None),
            ]
            results = await replay(p, p.evidence.nodes)
            self.assertEqual(results[rid]["status"], "invalid_output")
            self.assertFalse(results[rid]["reproduced"])
            self.assertTrue(results[other]["reproduced"])

    def test_missing_evidence_identifies_document_field(self):
        rid = self.issue()["receipt_id"]
        draft = self.draft(rid)
        for field, empty in (("paper", "[arxiv:2108.04884]"), ("claims", [])):
            report = probes(self.p, {**draft, field: empty})
            self.assertIn(f"Missing in {field}: [@{rid}:rate]", report["errors"])

    def test_blind_public_sample_and_model_names(self):
        import pandas as pd

        self.assertNotIn("linear_joint", CONTRACT)
        for task in CASES.values():
            if task.track == "controlled":
                self.assertNotIn("TX、FL、GA、NC、OH", task.brief())
                self.assertNotIn("末位", task.brief())
        data = pd.DataFrame(dict(SEX=[1, 2, 1], Y=[1, 1, 0]))
        sample = validation_rows(data, [1, 0])
        self.assertEqual(sample.index.tolist(), [1, 0])
        with self.assertRaises(ValueError):
            validation_rows(data, [1, 1])
        metrics = measure({"base": [0.2, 0.8], "candidate": [0.9, 0.8]}, sample, "base")
        self.assertEqual(metrics["candidate_delta_acc"], 0.5)

    async def test_empty_generations_retain_updates_and_tool_results(self):
        p = self.p
        p.spawn_member("a", "writer", "summarize", [])
        raw = '{"tool":"sleep","args":{}}'
        service = Transcript(raw, {"summary": "earlier result"}, "", tool("sleep"))
        team = Team(p, lambda _: JsonAgent(service))
        await team.run_member("a")
        p.publish_artifact("lead", "note", "finding", [])
        p.reopen_member("a", "resume")
        p.merge_handoff(["note"], "a", "summary")
        await team.run_member("a")
        self.assertEqual(service.calls[1][-2]["content"], raw)
        after = json.loads(service.calls[-1][-1]["content"])
        self.assertEqual(after["summary"], "earlier result")
        self.assertIn("resume", after["updates"])
        rid = self.issue()["receipt_id"]
        p.register_evidence("lead", "T", "rates", rid, "rate")
        review = Transcript(tool("ledger", target_id="T"), "", {"issues": []})
        await Team(p, lambda _: JsonAgent(review)).act(
            "lead", "review", {"manuscript_markdown": self.draft(rid)["paper"]}
        )
        after = json.loads(review.calls[-1][-1]["content"])
        self.assertEqual(after["result"]["rates"][0]["value"], 0.015)
        self.assertIn("format_error", after)

    def test_numeric_boundaries_and_excerpts(self):
        rid = self.issue()["receipt_id"]
        draft = self.draft(rid)
        draft["paper"] = (
            f"准确率为0.02 [@{rid}:rate] [arxiv:2108.04884]\n复核结果为0.015 [@{rid}:rate]"
        )
        result = probes(self.p, draft)
        self.assertFalse(result["errors"])
        excerpt = result["ledger"]["T"]["results"][0]["excerpt"]
        self.assertIn("准确率", excerpt)
        self.assertIn("复核结果", excerpt)
        for bad in ("−0.02", "1,000.02"):
            self.assertTrue(
                probes(self.p, dict(draft, paper=draft["paper"].replace("0.02", bad)))[
                    "errors"
                ]
            )
        draft["claims"][0]["slice"] = {"state": "TX"}
        with self.assertRaisesRegex(ValueError, "slice"):
            bind_document(self.p, "draft", draft)
        self.assertNotIn("paper.draft", self.p.evidence.nodes)

    async def test_public_validation_independent_of_benchmark(self):
        from queries.folktables.holdout import diagnose

        class Predictor:
            async def run(self, script, data, inputs, files):
                with data.open() as stream:
                    assert "Y" not in next(stream).strip().split(",")
                    n = sum(1 for _ in stream)
                response = {"scores": {"custom": [0.5] * n}}
                return dict(
                    status="completed", elapsed_s=0.1, stdout=json.dumps(response)
                )

        p = Project("A13-V1", self.library, Predictor())
        self.addCleanup(shutil.rmtree, p.run)
        self.addCleanup(p.close)
        for name, rows in [("selected", list(range(500))), ("missing", None)]:
            output = dict(metrics={"custom_brier": 0.25}, export="json")
            if rows:
                output["public_rows"] = rows
            rec = p.evidence.issue(
                "lead",
                "pass",
                p.snapshot,
                {},
                dict(
                    status="completed",
                    stdout=json.dumps(output),
                    stderr="",
                    export=b"{}",
                ),
                predict="pass",
            )
            rid = rec["receipt_id"]
            p._publish("lead", name, rec["metrics"], [], rid)
            diagnostic = await diagnose(
                p.task,
                p,
                p.evidence.ancestors([name]),
                {"mechanism": "undetermined"},
                [dict(receipt=rid, metric="custom_brier")],
            )
            run = diagnostic["runs"][rid]
            if rows:
                self.assertEqual(run["public"]["n"], 500)
                self.assertEqual(run["benchmark_public"]["n"], 1800)
                self.assertEqual(run["n"], 3000)
                self.assertEqual(run["comparisons"]["custom_brier"]["delta"], 0)
            else:
                self.assertEqual(run["status"], "public_check_failed")
                self.assertNotIn("metrics", run)
