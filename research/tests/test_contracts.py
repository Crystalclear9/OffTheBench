"""Research editing, review scope and structured verdict regressions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock

from runtime.adapter import verdict_schema
from runtime.assessment import probes, validate_issues, validate_responses, verdict_error, verdict_schema_for
from runtime.manuscript import Manuscript
from runtime.opencode import OpenCode
from runtime.rejudge import archived_request, replay


class Contracts(unittest.IsolatedAsyncioTestCase):
    def test_exact_fragments_with_line_hints(self):
        m = Manuscript()
        raw = "Prefix 42 counties.\n\n| A |\n|---|\nend"
        m.update(dict(manuscript_markdown=raw))
        m.update(dict(revision=1, edits=[
            dict(line=2, old="42 counties", new="[[r1:n]] counties"),
            dict(line=3, end_line=3, old="| A |\n|---|", new="| B |\n|---|"),
        ]))
        self.assertEqual(m.read(line=1)["text"], "Prefix [[r1:n]] counties.\n\n| B |\n|---|\nend")
        for bad in [dict(line=1, old="counties!", new="x"), dict(line=2, old="|", new="x"),
                    dict(line=9, old="end", new="x"), dict(old="aa", new="x")]:
            with self.assertRaisesRegex(ValueError, "No edits saved"):
                m.update(dict(revision=2, edits=[dict(old="end", new="aaa"), bad]))
            self.assertEqual(m.read(line=5)["text"], "end")
            self.assertEqual(m.revision, 2)

    def test_draft_pages_are_versioned_and_inclusive(self):
        m = Manuscript()
        lines = [str(k) for k in range(1, 140)]
        m.update(dict(manuscript_markdown="\n".join(lines)))
        page = m.read(line=2, count=120)
        self.assertEqual(page["end_line"], 51)
        chunks = [page["text"]]
        while "next" in page:
            page = m.read(**page["next"])
            chunks.append(page["text"])
        self.assertEqual("\n".join(chunks), "\n".join(lines[1:121]))
        self.assertEqual(m.read(line=34, end_line=35)["text"], "34\n35")
        self.assertEqual(m.read(revision="1", line=34, end_line="35")["text"], "34\n35")
        with self.assertRaisesRegex(ValueError, "Stale"):
            m.update(dict(revision="1", edits=[dict(old="139", new="changed")]))
        for args in [dict(line=True), dict(line=2, end_line=1), dict(line=3, count=0),
                     dict(line=1, end_line=2, count=2), dict(end_line=1), dict(line=3, end_line=140)]:
            with self.assertRaises(ValueError):
                m.read(**args)
        m.update(dict(revision=1, edits=[dict(old="139", new="changed")]))
        with self.assertRaisesRegex(ValueError, "Stale"):
            m.read(revision=1, line=52)

    def test_experiment_reply_diagnostics_keep_receipt_checks(self):
        p = Mock(reviews=[dict(timestamp_ns=10, issues=[dict(id="R2")])])
        p.visible_receipts.return_value = {"old", "new"}
        p.evidence.receipts = {"old": dict(timestamp_ns=10), "new": dict(timestamp_ns=11)}
        def errors(receipt, cited):
            reply = dict(action="experiment", explanation="Checked", receipt=receipt)
            return validate_responses(p, dict(receipts=cited), {"R2": reply})[1]
        for receipt, message in [(None, "responses.R2.receipt"), ([], "responses.R2.receipt"),
                                 ("hidden", "Unknown or stale"), ("old", "after this review"),
                                 ("new", "missing from the manuscript")]:
            self.assertIn(message, errors(receipt, ["old"])[0])
        self.assertEqual(errors("new", ["new"]), [])

    def test_line_edits_are_atomic_and_versioned(self):
        m = Manuscript()
        m.update({"manuscript_markdown": "A\nB\nA\nB"})
        edit = dict(line=3, end_line=4, old="A\nB", new="C")
        with self.assertRaisesRegex(ValueError, "Missing revision"):
            m.update(dict(edits=[edit]))
        with self.assertRaisesRegex(ValueError, "Stale"):
            m.update(dict(revision=2, edits=[edit]))
        for bad in (dict(edit, line=True), dict(edit, end_line=7), dict(edit, old="A")):
            with self.assertRaises(ValueError):
                m.update(dict(revision=1, edits=[dict(old="B\nA", new="D\nA"), bad]))
            self.assertEqual(m.read(line=1)["text"], "A\nB\nA\nB")
        m.update(dict(revision=1, edits=[edit]))
        self.assertEqual(m.read(line=1)["text"], "A\nB\nC")
        self.assertEqual(m.revision, 2)

    async def test_edit_is_private_and_does_not_submit(self):
        p = Mock(members={"lead": None, "child": None}, preflight_errors={"edit": 0})
        team = OpenCode(p, None)
        team.final = None
        team.issues = [dict(id="R1")]
        team.manuscript.update(dict(manuscript_markdown="A"))
        args = dict(revision=1, edits=[dict(old="A", new="B", line=1)])
        with self.assertRaises(PermissionError):
            await team.dispatch("child", "child", "edit", args)
        result = await team.dispatch("lead", "s", "edit", args)
        self.assertEqual(result["revision"], 2)
        self.assertEqual(result["missing_responses"], ["R1"])
        self.assertIsNone(team.final)
        with self.assertRaises(ValueError):
            await team.dispatch("lead", "s", "edit", dict(revision=2, responses={}))

    def test_invalidation_uses_only_the_review_graph(self):
        issue = dict(id="R1", aspect="scope", target_id="T", request="recompute", invalidate=["name", "r1"])
        graph = {"r1": dict(name="name")}
        self.assertEqual(validate_issues([issue], [], graph)[0]["invalidate"], ["r1"])
        self.assertEqual(issue["invalidate"], ["name", "r1"])
        for kind in ("minor", "Suggestion", None):
            with self.assertRaisesRegex(ValueError, "kind"):
                validate_issues([dict(issue, kind=kind)], [], graph)
        for bad in (["other"], ["name", "r3"], [["r1"]], ["r1"]):
            with self.assertRaises(ValueError):
                validate_issues([dict(issue, invalidate=bad)], [], dict(graph, r2=dict(name="r1")))

    def test_bad_paper_brackets_grouped_without_hiding_other_errors(self):
        project = Mock()
        project.evidence.nodes = {}
        project.library.info.side_effect = KeyError
        text = "[[arxiv:1234.12345]]\n[[doi:unknown]] [[calc:todo]]\n[[repec:x:y]]"
        project.evidence.receipts = {}
        errors = probes(project, dict(paper=text, claims=[], sources=[]))["errors"]
        self.assertEqual(sum("single brackets" in s for s in errors), 1)
        self.assertTrue(any("Line 1, 2, 3" in s for s in errors))
        self.assertTrue(any("unfinished calculation" in s for s in errors))
        self.assertTrue(any("Unknown reference" in s for s in errors))

    def test_schema_driven_by_case_and_review(self):
        natural = verdict_schema_for([], controlled=False)
        self.assertNotIn("mechanism", natural["properties"])
        self.assertEqual(natural["properties"]["closure"]["required"], [])
        schema = verdict_schema_for(["R1", "R10"], controlled=True, mechanisms=("a", "b"))
        self.assertEqual(schema["properties"]["closure"]["required"], ["R1", "R10"])
        self.assertEqual(schema["properties"]["mechanism"]["enum"], ["a", "b"])
        self.assertTrue(verdict_error({}))
        self.assertTrue(verdict_error(dict(supported=True, closure={"R1": "resolved"}, nonblocking=["R1"])))

    async def test_frozen_judge_does_not_rewrite_history(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            summary = dict(id="run", status="evaluation_error", track="natural", instance="A01")
            first = dict(paper="paper", responses={}, reviews=[])
            messages = [dict(role="system", content="Assess"), dict(role="user", content=json.dumps(first))]
            event = dict(event="inference_start", member="judge", prefix=0, run="run", suffix=messages)
            for file, data in [("summary.json", summary), ("review.json", {"rounds":[]}),
                               ("responses.json", {}), ("events.jsonl", event)]:
                (d / file).write_text(json.dumps(data))
            (d / "paper.md").write_text("paper")
            service = Mock(model="judge", generate=AsyncMock(return_value=("{}", {})))
            result = await replay(d, service)
            self.assertTrue(result["diagnostic_only"])
            self.assertTrue(result["format_error"])
            self.assertEqual(service.generate.call_args.args[0], messages)
            self.assertIsNone(verdict_schema.get())
            self.assertEqual(json.loads((d / "summary.json").read_text()), summary)
            (d / "paper.md").write_text("changed")
            with self.assertRaises(ValueError):
                archived_request(d)
