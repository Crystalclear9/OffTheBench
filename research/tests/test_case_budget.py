"""Shared per-case deadline and actionable tool feedback."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from otb.batch import run_batch
from otb.manuscript import Manuscript
from otb.opencode import OpenCode


class CaseBudget(unittest.IsolatedAsyncioTestCase):
    async def test_late_delivery_leaves_only_remaining_evaluation_time(self):
        project = SimpleNamespace()
        clock = Mock()
        clock.monotonic.side_effect = [0, 2, 1682]
        with (patch("otb.batch.time", clock), patch("otb.batch.signing_key"),
              patch("otb.batch.Project", return_value=project),
              patch("otb.batch.deliver") as deliver, patch("otb.batch.evaluate") as evaluate):
            await run_batch(["A07"], None, object(), deadline=1680,
                            evaluation_timeout=300, case_timeout=1770)
        self.assertEqual(deliver.await_args.args[-1], 1680)
        self.assertEqual(evaluate.await_args.kwargs["evaluation_timeout"], 88)

    async def test_reject_shared_budget_for_multiple_cases(self):
        with self.assertRaisesRegex(ValueError, "one case"):
            await run_batch(["A01", "B05"], None, object(), case_timeout=1770)

    async def test_export_guidance(self):
        team = Mock(p=Mock(members={"worker": None}), final=None)
        with self.assertRaisesRegex(ValueError, "report.*export"):
            await OpenCode.dispatch(team, "worker", "s", "experiment", {"export": "csv"})
        team.p.experiment.assert_not_called()

    def test_read_initial_lines(self):
        draft = Manuscript()
        draft.update({"manuscript_markdown": "first\nsecond"})
        self.assertEqual(draft.read(count=1)["text"], "first")
