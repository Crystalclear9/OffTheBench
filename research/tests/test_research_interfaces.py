"""Regression cases from the Qwen4 research runs. No live model is required."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

from runtime.library import Library
from runtime.manuscript import Manuscript
from runtime.opencode import OpenCode, config, generation_options, model_limits
from runtime.project import Project


class Limits(unittest.TestCase):
    def test_provider_matches_explicit_generation_and_reserves_server_space(self):
        env = dict(OTB_MODEL="test", OTB_BASE_URL="http://localhost", OTB_CONTEXT_LENGTH="98304",
                   OTB_OUTPUT_LENGTH="40960", OTB_SERVER_CONTEXT_LENGTH="131072")
        with patch.dict(os.environ, env, clear=True):
            self.assertEqual(model_limits(), dict(context=98304, input=90112, output=40960))
            os.environ["OTB_GENERATION"] = '{"max_tokens": 32768, "top_p": 0.9}'
            self.assertEqual(generation_options(), dict(max_tokens=32768, top_p=0.9))
            spec = config()["provider"]["otb"]["models"]["test"]
            self.assertEqual(spec["limit"], dict(context=98304, input=98304, output=32768))
            for limit in (0, True, -1, 131072, 0.5, "8192", None):
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    os.environ["OTB_GENERATION"] = json.dumps(dict(max_tokens=limit))
                    model_limits()
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(model_limits())
            self.assertEqual(generation_options(), {})


class Interfaces(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Library()

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        with patch("runtime.project.ROOT", Path(temp.name)):
            self.p = Project("C01", self.library, AsyncMock(), key=b"test")
        self.addCleanup(self.p.close)
        self.team = OpenCode(self.p, None)
        self.team.shared, self.team.final = set(), None

    async def issue(self, name="results", **metrics):
        self.p.pool.run.return_value = dict(status="completed", stdout=json.dumps(dict(metrics=metrics)), stderr="")
        return await self.team.experiment("lead", name, script="pass")

    async def test_calendar_labels_are_distinct_from_signed_values(self):
        rid = (await self.issue(neg_2016=55, mean=6.836))["receipt"]
        text = f"2016 年 [[{rid}:neg_2016]] 行，2020年[[{rid}:mean]]。 [arxiv:2108.04884]"
        draft, _ = self.team.prepare("review", dict(manuscript_markdown=text))
        self.assertIn(f"2016 年 55 [@{rid}:neg_2016]", draft["paper"])
        self.assertIn(f"2020年6.836 [@{rid}:mean]", draft["paper"])
        for bad in (f"2016 年 [@{rid}:neg_2016]", f"2016 [[{rid}:neg_2016]]", f"2 年 [[{rid}:neg_2016]]",
                    f"2016 年 99 [[{rid}:neg_2016]]", f"2016 年 [[{rid}:mean]]%"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.team.prepare("review", dict(manuscript_markdown=text + "\n" + bad))

    async def test_unknown_id_suggests_a_visible_key_without_rebinding(self):
        rid = (await self.issue(rate=0.2))["receipt"]
        paper = "[arxiv:2108.04884] [[r000:rate]]"
        with self.assertRaisesRegex(ValueError, "Unknown or stale") as err:
            self.team.prepare("review", dict(manuscript_markdown=paper))
        self.assertIn(f"[[{rid}:rate]]", str(err.exception))
        self.p.invalidate("results", "bad sample")
        with self.assertRaises(ValueError) as err:
            self.team.prepare("review", dict(manuscript_markdown=paper))
        self.assertNotIn(rid, str(err.exception))

    async def test_large_metric_pages_are_complete_and_scoped(self):
        metrics = {f"group.{k}": k for k in range(87)}
        first = await self.issue(**metrics)
        rid = first["receipt"]
        self.assertEqual(len(first["metrics"]), 32)
        self.assertEqual(first["metric_count"], len(metrics))
        self.assertEqual(first["continue_with"], "research_evidence")
        self.assertEqual(self.p.evidence.receipts[rid]["metrics"], metrics)
        values = list(first["metrics"].values())
        await self.issue("another", **{"group.86": -1})
        page = first
        while page.get("next"):
            page = await self.team.act("lead", "evidence", page["next"])
            self.assertEqual(set(page["sources"]), {rid})
            values.extend(row["value"] for row in page["sources"][rid]["results"])
        self.assertEqual(values, list(range(87)))
        self.assertEqual(self.p.measurements("lead", metric="group.86")["total"], 2)
        self.assertEqual(self.p.measurements("lead", metric="group.86", receipt=rid)["total"], 1)
        self.p.spawn_member("other", "researcher", "read")
        self.assertEqual(self.p.measurements("other", receipt=rid)["total"], 0)
        self.p.invalidate("results", "wrong group")
        self.assertEqual(self.p.measurements("lead", **first["next"])["total"], 0)
        with self.assertRaises(ValueError):
            self.p.measurements("lead", metric="")

    async def test_library_citation_and_cursor_preserve_one_reader(self):
        self.p.spawn_member("reader", "researcher", "check")
        pid = "2108.04884"
        meta = await self.team.act("reader", "info", dict(paper_id="[arxiv:" + pid + "]"))
        self.assertEqual(meta, self.library.info(pid))
        self.assertFalse(self.p.read_papers["reader"])
        first = await self.team.act("reader", "read", dict(paper_id="arxiv:" + pid))
        self.assertEqual(first["next"]["paper_id"], pid)
        second = self.p.research("reader", "read", next=first["next"])
        self.assertEqual(first["text"] + second["text"], self.library.read(pid)[:24000])
        self.assertEqual(self.p.read_papers["reader"], {pid})
        with self.assertRaisesRegex(ValueError, "paper_id"):
            await self.team.act("reader", "read", {})
        with self.assertRaises(ValueError):
            self.p.research("reader", "read", paper_id="different", next=first["next"])
        with self.assertRaises(ValueError):
            self.p.research("reader", "read", paper_id="arxiv:" + pid + "v999")
        doi = "10.1162/rest_a_00039"
        self.assertEqual(self.p.research("reader", "info", paper_id=doi), self.library.info("doi:" + doi))
        self.p.research("reader", "read", paper_id=f"[@doi:{doi}]", section=3)
        self.assertEqual(self.p.read_papers["reader"], {pid, "doi:" + doi})

    def test_literal_draft_search_is_versioned(self):
        draft = Manuscript()
        self.assertFalse(draft.read()["has_draft"])
        draft.update(dict(manuscript_markdown="\n".join(["[row].", "row"] * 23)))
        page = draft.read(find="[row].")
        cursor = page["next"]
        matches = list(page["matches"])
        while "next" in page:
            page = draft.read(**page["next"])
            matches.extend(page["matches"])
        self.assertEqual([hit["line"] for hit in matches], list(range(1, 47, 2)))
        draft.update(dict(revision=1, edits=[dict(old="[row].", new="changed", line=1)]))
        with self.assertRaisesRegex(ValueError, "Stale"):
            draft.read(**cursor)
        for args in (dict(find=""), dict(find="a\nb"), dict(find="row", count=1)):
            with self.assertRaises(ValueError):
                draft.read(**args)

    async def test_stage_replies_then_revalidate_at_submission(self):
        async def call(method, **args):
            return await self.team.dispatch("lead", "s", method, args)

        rid = (await self.issue(n=55))["receipt"]
        issues = [dict(id=k, target_id="sample", aspect="units", request="Clarify") for k in ("R1", "R2")]
        self.team.review = AsyncMock(return_value=issues)
        await call("review", manuscript_markdown=f"Count [[{rid}:n]] [arxiv:2108.04884]")
        reply = dict(action="text", explanation="Define station-days.")
        with self.assertRaises(ValueError):
            await call("edit", revision=1, responses={"extra": reply}, edits=[dict(old="Count", new="Rows")])
        self.assertEqual((await call("draft"))["revision"], 1)
        page = await call("edit", revision=1, responses={"R1": reply}, edits=[dict(old="Count", new="Station-days")])
        self.assertEqual(page["missing_responses"], ["R2"])
        detail = await call("draft", issue="R1")
        self.assertEqual((detail["issue"], detail["response"]), (issues[0], reply))
        page = await call("edit", revision=2, responses={}, edits=[dict(old="Station-days", new="Valid station-days")])
        self.assertEqual((page["response_ids"], page["missing_responses"]), (["R1"], ["R2"]))
        with self.assertRaisesRegex(ValueError, "Missing responses"):
            await call("submit", revision=page["revision"])
        page = await call("edit", revision=page["revision"], responses={"R2": dict(action="experiment", receipt=rid, explanation="Rerun")})
        with self.assertRaisesRegex(ValueError, "after this review"):
            await call("submit", revision=page["revision"])
        await call("submit", revision=page["revision"], responses={"R2": reply})
        self.assertEqual(set(self.team.final["responses"]), {"R1", "R2"})
        self.assertEqual(len(self.p.reviews), 1)
        self.assertTrue(self.p.reviews[0]["paper"].startswith("Count"))
