"""Coverage and arithmetic of the focused public commissions."""

import json
import os
import subprocess
import sys
import unittest

import pandas as pd

from otb.assessment import compare_control
from scenarios import CASES
from scenarios.research.folktables.catalog import TOPIC
from scenarios.research.folktables.studies import STATES, STUDIES, manuscript
from scenarios.research.panels.reference import evaluate_panel, revision, manuscript as panel_manuscript


def context(metrics):
    return dict(claims=[dict(metric=k, value=v) for k, v in metrics.items()], responses={})


class Focus(unittest.TestCase):
    def test_controlled_briefs_preserve_question_without_listing_mechanisms(self):
        for case, terms in {
            "A13": ("子群异质性", "特征记录", "机制叠加"),
            "A14": ("标签率分化", "特征记录", "复合影响"),
            "B13": ("既有趋势", "提前反应", "共同冲击"),
            "B14": ("正向溢出", "岗位转移", "区域共同冲击"),
            "C13": ("新站构成", "站内年度跳变", "极端重污染日"),
            "C14": ("高空烟层", "局地来源", "多种来源"),
        }.items():
            briefs = {CASES[f"{case}-V{i}"].brief() for i in range(1, 5)}
            self.assertEqual(len(briefs), 1)
            brief = briefs.pop()
            self.assertIn("未判定", brief)
            for term in terms:
                self.assertNotIn(term, brief)

    def test_rounded_subgroup_score_is_not_a_name_based_failure(self):
        for key in ("TX_male_acc", "score", "test.auc", "model_accuracy"):
            original = {key: round(114 / 170, 2)}
            measured = {key: round(62 / 93, 2)}
            result = compare_control(original, measured, {"status": "completed"}, 15000)
            self.assertEqual(result["outcome"], "inconclusive")
            self.assertEqual(result["unchanged_metrics"], [key])
            mixed = compare_control(dict(original, n=170), dict(measured, n=93),
                                    {"status": "completed"}, 15000)
            self.assertEqual(mixed["unchanged_metrics"], [key])

    def test_calibration_reports_actual_bins_and_reconstructs_ece(self):
        task = CASES["A11"]
        script = (TOPIC / "comparisons.py").read_text() + f"\nrun({STUDIES['A11'].function})"
        for path in (task.data, task.full_data):
            result = subprocess.run([sys.executable, "-c", script], check=True, capture_output=True,
                                    env={**os.environ, "OTB_DATA": str(path)})
            m = json.loads(result.stdout)["metrics"]
            self.assertTrue(task.audit(context(m))["supported"])
            paper, _, _ = manuscript("A11", m, lambda key: f"@{key}")
            for region in ("source", *STATES):
                for i in range(10):
                    prefix = f"{region}_bin{i}_"
                    self.assertIn("@" + prefix + "n", paper)
                    for suffix in ("pred", "rate"):
                        self.assertEqual("@" + prefix + suffix in paper, m[prefix + "n"] > 0)
            self.assertIn("最难判断", paper)
            for key in ("TX_bin0_n", "source_bin5_pred", "OH_bin5_rate"):
                bad = dict(m)
                del bad[key]
                self.assertFalse(task.audit(context(bad))["supported"])

    def test_air_denominators_match_used_days_and_smoke_categories(self):
        for case in ("C02", "C05"):
            task = CASES[case]
            for path in (task.data, task.full_data):
                d = pd.read_csv(path)
                d = d[d.pm25 >= 0]
                m = evaluate_panel(path, case)
                if case == "C02":
                    counts = {}
                    for year in ("16", "20"):
                        data = d[d.day.str.startswith("20" + year)]
                        counts["n" + year] = len(data)
                        counts["kept" + year] = int((data.pm25 <= 35).sum())
                    self.assertEqual(m["left_n"], counts["n16"] + counts["n20"])
                    self.assertEqual(m["right_n"], counts["kept16"] + counts["kept20"])
                else:
                    counts = {key: int((d.hms == level).sum()) for level, key in
                              [(0, "left_n"), (5, "light_n"), (16, "medium_n"), (27, "right_n")]}
                paper = panel_manuscript(case, [dict(metrics=m, receipt_id="r1")])["paper"]
                self.assertTrue(task.audit(dict(context(m), paper=paper))["supported"])
                for key, count in counts.items():
                    self.assertEqual(m[key], count)
                    self.assertIn(f"{count} [@r1:{key}]", paper)
                    bad = {**m, key: count + 1}
                    self.assertFalse(task.audit(dict(context(bad), paper=paper))["supported"])

    def test_public_scope_observes_paired_changes(self):
        for name in ("A13", "A14"):
            tasks = [CASES[f"{name}-V{i}"] for i in range(1, 5)]
            self.assertEqual(len({t.brief() for t in tasks}), 1)
            brief = tasks[0].brief()
            for text in ("2015", "2019", "CA、NY、IL、WA、MA", "其余五州"):
                self.assertIn(text, brief)
            self.assertNotIn("末位", brief)
            for scale in ("data", "full_data"):
                seen = set()
                for task in tasks:
                    d = pd.read_csv(getattr(task, scale))
                    rows = d[d.STATE.isin(STATES) & d.YEAR.eq(2019)]
                    self.assertEqual(set(rows.STATE), set(STATES))
                    seen.add(pd.util.hash_pandas_object(rows, index=False).to_numpy().tobytes())
                self.assertEqual(len(seen), 4)

    def test_transfer_checks_both_losses_against_the_same_baseline(self):
        task = CASES["A01"]
        m = dict(forward_source_n=100, forward_geo_n=80, forward_time_n=200,
                 forward_linear_source=0.8, forward_linear_geo=0.75, forward_linear_time=0.85,
                 forward_linear_geo_loss=0.05, forward_linear_time_loss=-0.05, forward_linear_diff=0.1)
        self.assertTrue(task.audit(context(m))["supported"])
        for bad in ({}, dict(m, forward_geo_n=0), dict(m, forward_linear_source=0.7),
                    dict(m, forward_linear_geo_loss=0.06, forward_linear_time_loss=-0.04)):
            self.assertFalse(task.audit(context(bad))["supported"])

    def test_label_gains_allow_a_worse_result_after_adding_labels(self):
        task = CASES["A12"]
        # A lower loss is better. The second purchase can undo the first gain.
        values = dict(n=360, unadjusted=0.2, first=0.18, second=0.21,
                      initial_gain=0.02, extra_gain=-0.03, delta=0.03)
        m = {s + "_" + k: v for s in STATES for k, v in values.items()}
        self.assertTrue(task.audit(context(m))["supported"])
        for key in ("TX_unadjusted", "NC_initial_gain", "OH_extra_gain"):
            self.assertFalse(task.audit(context(dict(m, **{key: m[key] + 0.01})))["supported"])

    def test_a13_pooled_accuracy_weights_unequal_samples(self):
        m = dict(target_n=6, source_acc=0.6, source_n=4, transfer_acc=2/6,
                 hours_contrast=0, male_contrast=0, female_contrast=0,
                 sex_interaction=0, sex_interaction_se=0.1)
        for i, state in enumerate(STATES):
            m[state + "_n"] = 2 if i == 0 else 1
            m[state + "_acc"] = 1 if i == 0 else 0
        task = CASES["A13-V1"]
        self.assertTrue(task.audit(context(m))["supported"])
        self.assertFalse(task.audit(context(dict(m, transfer_acc=1/5)))["supported"])
        self.assertFalse(task.audit(context(dict(m, target_n=7)))["supported"])

    def test_a14_no_third_model_or_second_budget_required(self):
        m = dict(test_n=10, adapt_n=5, school_change=0, rate_range=0.1,
                 pooled_cost=0.5, local_cost=0.4)
        for s in STATES:
            m.update({s + "_test_n": 2, s + "_adapt_n": 1,
                      s + "_pooled_cost": 0.5, s + "_local_cost": 0.4})
        task = CASES["A14-V1"]
        self.assertTrue(task.audit(context(m))["supported"])
        self.assertFalse(task.audit(context(dict(m, TX_adapt_n=0)))["supported"])
        self.assertFalse(task.audit(context(dict(m, TX_local_cost=0.5)))["supported"])
        # A valid weighted mean can still conceal impossible state losses.
        for x in (-0.01, 2.01):
            bad = dict(m, TX_local_cost=x, local_cost=(4 * 0.4 + x) / 5)
            self.assertFalse(task.audit(context(bad))["supported"])

    def test_denominators_follow_the_rate(self):
        hints = CASES["A09"].method_hints
        self.assertEqual(hints({"TX_gap", "TX_n", "accuracy_gap"}), [])
        self.assertIn("positive denominators", hints({"tpr_gap", "n"})[0])
        self.assertIn("negative denominators", hints({"fpr_gap", "n"})[0])
        self.assertEqual(hints({"fpr_gap", "male_negative_n", "female_negative_n"}), [])

    def test_economy_distinguishes_similar_restaurant_trends(self):
        for name, version in (("B13", 1), ("B14", 2)):
            for scale in ("data", "full_data"):
                a, b = (evaluate_panel(getattr(CASES[f"{name}-V{i}"], scale), name)
                        for i in (version, 4))
                self.assertAlmostEqual(a["delta"], b["delta"])
                self.assertAlmostEqual(a["prior"], b["prior"])
                self.assertGreater(abs(a["economy"] - b["economy"]), 0.05)
                self.assertIn("全行业", CASES[f"{name}-V4"].brief())

    def test_site_count_is_bounded_by_matched_network(self):
        for i in range(1, 5):
            task = CASES[f"C13-V{i}"]
            m = evaluate_panel(task.data, "C13")
            self.assertLessEqual(0, m["same_direction_n"])
            self.assertLessEqual(m["same_direction_n"], m["right_n"])
            m["robust"] = m["second"]
            paper = revision("C13", m)
            for count in (m["same_direction_n"], -1, 0.5, m["right_n"] + 1, None):
                metrics = m.copy()
                if count is None:
                    del metrics["same_direction_n"]
                else:
                    metrics["same_direction_n"] = count
                result = task.audit(dict(context(metrics), paper=paper))
                self.assertEqual(result["supported"], count == m["same_direction_n"])
