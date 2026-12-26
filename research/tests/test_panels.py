"""Scientific and interface invariants of Research topics B and C."""

import hashlib
import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from otb import ROOT
from otb.assessment import compare_control, verdict_error
from otb.workload import phases
from scenarios import CASES
from scenarios.research.panels import reference
from scenarios.research.panels.briefs import MECHANISMS
from scenarios.research.panels.catalog import CASES as PANELS


def read(path):
    return pd.read_csv(path, dtype=reference.DTYPES)


class Panels(unittest.TestCase):
    def test_inventory_and_blinding(self):
        self.assertEqual(len(CASES), 60)
        self.assertEqual(len({t.commission for t in CASES.values()}), 42)
        self.assertEqual(len({t.brief() for t in CASES.values()}), 42)
        for topic in "ABC":
            group = [t for name, t in CASES.items() if name.startswith(topic)]
            self.assertEqual(len(group), 20)
            self.assertEqual(sum(t.track == "natural" for t in group), 12)
        for case, labels in MECHANISMS.items():
            versions = [PANELS[f"{case}-V{i}"] for i in range(1, 5)]
            self.assertEqual(len({t.brief() for t in versions}), 1)
            self.assertEqual(len({t.data_description for t in versions}), 1)
            self.assertEqual({t.mechanism for t in versions}, set(labels))
            self.assertEqual({t.mas_delegates for t in versions}, {2})
            for task in versions:
                self.assertNotIn(task.panel, task.brief())
                self.assertNotIn(task.mechanism, task.brief())
                self.assertNotIn(task.panel, reference.script(case))

    def test_nested_samples_and_pairing(self):
        for topic, unit, counts, changed in [
            ("B", "county", (21960, 72468, 18612), ["ln_jobs", "ln_total"]),
            ("C", "station", (78386, 120275, 27053), ["pm25"]),
        ]:
            baseline = read(PANELS[topic + "01"].full_data).drop(columns=changed)
            private_baseline = None
            for task in {
                t.panel: t for k, t in PANELS.items() if k.startswith(topic)
            }.values():
                with self.subTest(panel=task.panel):
                    short, full = read(task.data), read(task.full_data)
                    self.assertEqual((len(short), len(full)), counts[:2])
                    pd.testing.assert_frame_equal(full.drop(columns=changed), baseline)
                    selected = (
                        full.period.between(61, 80)
                        if topic == "B"
                        else full.station.isin(short.station)
                    )
                    pd.testing.assert_frame_equal(
                        short, full[selected].reset_index(drop=True)
                    )
                    for path in (task.data, task.full_data):
                        meta = json.loads(path.with_suffix(".json").read_text())
                        self.assertEqual(
                            meta["sha256"],
                            hashlib.sha256(path.read_bytes()).hexdigest(),
                        )
                    if task.mechanism:
                        hidden = read(ROOT / "private/panels" / (task.panel + ".csv"))
                        self.assertEqual(len(hidden), counts[2])
                        self.assertFalse(set(full[unit]) & set(hidden[unit]))
                        stable = hidden.drop(columns=changed)
                        if private_baseline is None:
                            private_baseline = stable
                        pd.testing.assert_frame_equal(stable, private_baseline)

    def test_boundary_and_coverage(self):
        b = read(CASES["B02"].data)
        self.assertTrue(b.county.str.len().eq(5).all())
        mw = b.pivot(index="county", columns="period", values="ln_min")
        raised = mw[69] - mw[68] > 0.005
        self.assertEqual(raised.groupby(raised.index.str[:2]).nunique().max(), 1)
        linked = b.neighbors.dropna().str.split("|").explode()
        self.assertTrue(set(linked) <= set(b.county))
        c = read(CASES["C05"].data)
        self.assertTrue(c.pm25.lt(0).any())
        self.assertTrue(
            c.loc[~c.day.str.startswith("2020"), ["hms", "tmmx", "rmax"]]
            .isna()
            .all()
            .all()
        )
        self.assertEqual(set(c.hms.dropna()), {0, 5, 16, 27})

    def test_contrasts_and_independent_signals(self):
        for name, task in PANELS.items():
            with self.subTest(instance=name):
                paths = [task.data, task.full_data]
                if task.mechanism:
                    paths.append(ROOT / "private/panels" / (name + ".csv"))
                for path in paths:
                    m = reference.evaluate_panel(path, task.commission)
                    self.assertTrue(all(map(math.isfinite, m.values())))
                    self.assertGreater(min(m["left_n"], m["right_n"]), 0)
                    if task.mechanism:
                        self.assertEqual(
                            reference.interpret(task.commission, m)[0], task.mechanism
                        )

    def test_permutation(self):
        with TemporaryDirectory() as folder:
            for name, col in (("B14-V2", "ln_jobs"), ("C14-V4", "pm25")):
                task = PANELS[name]
                path = Path(folder) / "control.csv"
                n = task.make_control(task.data, path)
                actual, control = read(task.data), read(path)
                self.assertEqual(n, len(actual))
                if name.startswith("B"):
                    self.assertFalse(actual.ln_avg.equals(control.ln_avg))
                    pd.testing.assert_series_equal(actual.ln_avg.sort_values(ignore_index=True),
                                                   control.ln_avg.sort_values(ignore_index=True))
                self.assertFalse(actual[col].equals(control[col]))
                self.assertEqual(sorted(actual[col]), sorted(control[col]))
                stable = (
                    ["county", "period", "ln_min", "neighbors"]
                    if name.startswith("B")
                    else ["station", "day", "hms"]
                )
                pd.testing.assert_frame_equal(actual[stable], control[stable])
                m = reference.evaluate_panel(task.data, task.commission)
                row = {"status": "completed"}
                self.assertEqual(compare_control(m, m, row, n)["outcome"], "inconclusive")
                measured = reference.evaluate_panel(path, task.commission)
                self.assertEqual(compare_control(m, measured, row, n)["outcome"], "passed")

    def test_judge_and_trace_agree(self):
        for case in MECHANISMS:
            task = PANELS[case + "-V1"]
            for label in (*task.mechanisms, "stable"):
                verdict = {"supported": True, "closure": {}, "mechanism": label}
                args = {"controlled": True, "mechanisms": task.mechanisms}
                error = verdict_error(verdict, **args)
                self.assertEqual(bool(error), label == "stable")
                events = [
                    {
                        "event": kind,
                        "member": "judge",
                        "request": "J",
                        "action": verdict,
                    }
                    for kind in ("inference_start", "inference_end")
                ]
                self.assertEqual(
                    phases(events, **args)["J"], "judge_format" if error else "judge"
                )

    def test_audit_rejects_invalid_samples(self):
        for case in ("C08", "C10", "C06"):
            m = reference.evaluate_panel(PANELS[case].data, case)
            m[{"C08": "first", "C10": "duration20", "C06": "continued"}[case]] = -1
            m["delta"] = m["second"] - m["first"]
            context = {
                "claims": [{"metric": key, "value": v} for key, v in m.items()],
                "responses": {},
                "paper": reference.revision(case, m),
            }
            self.assertFalse(reference.audit(case, context)["supported"])
