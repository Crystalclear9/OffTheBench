"""Commission selection and independent checks of the new scientific contrasts."""

import hashlib
import json
import os
import subprocess
import sys
import unittest

import pandas as pd

from otb import ROOT
from scenarios import CASES, CORE_CASES, select_cases
from scenarios.research import DIFFICULTY
from scenarios.research.folktables.catalog import TOPIC
from scenarios.research.folktables.studies import STATES
from scenarios.research.panels.air import study
from scenarios.research.panels.reference import evaluate_panel, valid_decomposition


class Catalogue(unittest.TestCase):
    def test_data_description_identifies_the_file(self):
        for k in ("A01", "B05", "C13-V3"):
            task = CASES[k]
            identifiers = {"A": (), "B": ("county", "neighbors"), "C": ("county", "station")}[k[0]]
            dtype = dict.fromkeys(identifiers, "str")
            option = f", dtype={dtype!r}" if dtype else ""
            self.assertIn(f"pd.read_csv(os.environ['OTB_DATA']{option})", task.data_description)
            frame = pd.read_csv(task.data, dtype=dtype)
            if k.startswith("B"):
                minimum = frame.pivot(index="county", columns="period", values="ln_min")
                raised = set(minimum.index[(minimum[69] - minimum[68]) > 0.005])
                neighbors = frame.drop_duplicates("county").set_index("county").neighbors.fillna("")
                self.assertEqual(sum(c not in raised and bool(raised.intersection(n.split("|")))
                                     for c, n in neighbors.items()), 24)
            elif k.startswith("C"):
                self.assertTrue(frame.county.str.len().eq(5).all())
                self.assertTrue(frame.station.str.contains("[A-Za-z]").any())
            self.assertNotIn(str(task.data), task.data_description)
            with task.data.open() as source:
                self.assertTrue(task.data_description.endswith(source.readline().strip()))

    def test_commission_levels_and_blinding(self):
        self.assertEqual(set(DIFFICULTY), {t.commission for t in CASES.values()})
        self.assertEqual(set(DIFFICULTY.values()), {"easy", "medium", "hard"})
        groups = {}
        for name, task in CASES.items():
            brief = task.brief()
            fingerprint = hashlib.sha256(brief.encode()).hexdigest()
            groups.setdefault(task.commission, set()).add((task.difficulty, fingerprint))
            self.assertNotRegex(brief, r"(?i)\b(easy|medium|hard)\b|难度等级|最低用时")
        self.assertTrue(all(len(group) == 1 for group in groups.values()))
        self.assertEqual(len({t.brief() for t in CASES.values()}), len(groups))
        for topic in "ABC":
            self.assertEqual({CASES[k].difficulty for k in CORE_CASES if k.startswith(topic)},
                             set(DIFFICULTY.values()))

    def test_selection_preserves_order_repetitions_and_pairs(self):
        self.assertEqual(select_cases(["core"]), list(CORE_CASES))
        self.assertEqual(select_cases(["core"], "medium"), ["A08", "B05", "C03"])
        self.assertEqual(select_cases(["B05", "B05"], "medium"), ["B05", "B05"])
        for level in set(DIFFICULTY.values()):
            self.assertEqual(select_cases(["C"], level),
                             [k for k in select_cases(["all"], level) if k.startswith("C")])
        for key in ("A13", "A14", "B13", "B14", "C13", "C14"):
            selected = select_cases(["all"], DIFFICULTY[key])
            self.assertEqual([k for k in selected if k.startswith(key)], [f"{key}-V{i}" for i in range(1, 5)])
        for group in (["A01"], ["core", "A"], ["all", "C03"]):
            with self.assertRaises(ValueError):
                select_cases(group, "hard")

    def test_list_needs_no_services_or_data(self):
        result = subprocess.run([sys.executable, "-m", "otb", "--list-cases", "--case", "core",
                                 "--difficulty", "easy"], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual([line.split("\t")[0] for line in result.stdout.splitlines()], ["A01", "B02", "C05"])


class Evidence(unittest.TestCase):
    def test_typical_station_day_keeps_each_valid_observation(self):
        rows = [("a", "2016-06-01", 10), ("b", "2016-06-01", 10), ("a", "2017-06-01", 100),
                ("a", "2020-06-01", 5), ("a", "2020-06-02", 5), ("b", "2020-06-01", 50),
                ("b", "2020-06-02", -1)]
        d = pd.DataFrame(rows, columns=["station", "day", "pm25"]).assign(hms=0)
        m = study(d, "C01")
        self.assertEqual((m["left_n"], m["right_n"]), (2, 3))
        self.assertEqual((m["first"], m["second"]), (-5, 10))

    def test_policy_weights_are_fixed_before_the_raise(self):
        from math import log
        from scenarios.research.panels.labor import study as labor

        # A small county gains jobs, a large one loses jobs, controls are flat.
        rows = [dict(county=c, period=q, ln_min=float(c != "control" and q >= 69),
                     ln_jobs=log(size) + (growth if q >= 69 else 0), ln_total=0, neighbors="")
                for c, size, growth in [("small", 10, 0.3), ("large", 90, -0.1), ("control", 40, 0)]
                for q in range(61, 73)]
        m = labor(pd.DataFrame(rows), "B08")
        self.assertEqual((m["left_n"], m["right_n"]), (2, 1))
        self.assertAlmostEqual(m["first"], 0.1)
        self.assertAlmostEqual(m["second"], -0.06)

    def test_selection_does_not_use_test_labels(self):
        script = (TOPIC / "comparisons.py").read_text() + "\nrun(ranking())"
        task = CASES["A05"]
        for path in (task.data, task.full_data):
            result = subprocess.run([sys.executable, "-c", script], capture_output=True, check=True,
                                    env={**os.environ, "OTB_DATA": str(path)})
            m = json.loads(result.stdout)["metrics"]
            self.assertLessEqual(m["gain"], m["upper_gain"] + 1e-10)
            self.assertGreaterEqual(m["upper_gain"], -1e-10)
            for s in STATES:
                chosen = "second" if m[s+"_val_tree"] > m[s+"_val_linear"] else "first"
                self.assertEqual(m[s+"_local"], m[s+"_"+chosen])
            def supported(data):
                claims = [dict(metric=k, value=v) for k, v in data.items()]
                return task.audit(dict(claims=claims, responses={}))["supported"]
            self.assertTrue(supported(m))
            self.assertFalse(supported(dict(m, gain=m["gain"] + 0.01)))
            self.assertFalse(supported(dict(m, FL_local=m["FL_local"] - 0.01)))

    def test_policy_window_keeps_counties_fixed(self):
        task = CASES["B05"]
        for path in (task.data, task.full_data):
            df = pd.read_csv(path)
            q = df.set_index(["year", "quarter", "county"]).sort_index()
            raised = q.loc[2001, 1].ln_min > q.loc[2000, 4].ln_min
            annual = df.groupby(["year", "county"])[["ln_jobs", "ln_total"]].mean()
            m = evaluate_panel(path, "B05")
            self.assertEqual((m["left_n"], m["right_n"]), (raised.sum(), (~raised).sum()))
            for key, end, start in (
                ("qoq_net", q.loc[2001, 1], q.loc[2000, 4]),
                ("yoy_net", q.loc[2001, 1], q.loc[2000, 1]),
                ("second", annual.loc[2001], annual.loc[2000]),
            ):
                change = (end.ln_jobs - end.ln_total) - (start.ln_jobs - start.ln_total)
                self.assertAlmostEqual(m[key], change[raised].mean() - change[~raised].mean())
            self.assertTrue(valid_decomposition("B05", m))
            self.assertFalse(valid_decomposition("B05", dict(m, qoq_net=m["second"])))

    def test_random_station_miss_is_conditional_on_alert(self):
        # Two alert days with 1/2 and 1/3 of sites exceeding the threshold.
        # One fully clear day and a single-station county supply neither alert.
        rows = [("X", "2020-06-01", [40, 1]), ("X", "2020-06-02", [50, 2, 3]),
                ("X", "2020-06-03", [3, 4]), ("Y", "2020-06-01", [55])]
        records = [dict(county=c, day=d, station=c+str(i), pm25=v, hms=0)
                   for c, d, values in rows for i, v in enumerate(values)]
        m = study(pd.DataFrame(records), "C08")
        self.assertEqual((m["left_n"], m["right_n"]), (3, 2))
        self.assertAlmostEqual(m["miss_rate"], (1/2 + 2/3) / 2)
        self.assertEqual(m["disagreement"], 1)

    def test_pollution_episodes_bridge_missing_but_not_clean_days(self):
        rows = [(2016, 1, 42), (2016, 3, 41), (2016, 4, 10),
                (2020, 1, 42), (2020, 2, 10), (2020, 3, 41)]
        d = pd.DataFrame([dict(station="s", day=f"{y}-06-0{i}", pm25=v, hms=0) for y, i, v in rows])
        m = study(d, "C10")
        self.assertAlmostEqual(m["delta"], 0)
        self.assertAlmostEqual(m["frequency"], 0)
        self.assertGreater(m["bridge_frequency"], 0)
        self.assertAlmostEqual(m["bridge_frequency"], -m["bridge_persistence"])

    def test_composition_and_longitudinal_evidence(self):
        for case in ("C03", "C06", "C08", "C10", "C12", "C13-V3"):
            task = CASES[case]
            for path in (task.data, task.full_data):
                m = evaluate_panel(path, task.commission)
                self.assertTrue(valid_decomposition(task.commission, m))
                if case == "C03":
                    self.assertAlmostEqual(m["coverage"] + m["composition"], -m["delta"])
                if case == "C13-V3":
                    self.assertGreater(m["lower_n"], m["right_n"]/2)
                    self.assertLess(m["falling_n"], m["right_n"]/2)
