"""Blinded task registry and evaluator-only diagnostics for panel studies."""

import asyncio
from dataclasses import dataclass

from otb import ASSETS, ROOT
from scenarios.research import ResearchTask, describe_csv

from .briefs import DESCRIPTION, MECHANISMS, QUESTIONS


@dataclass(frozen=True)
class Task(ResearchTask):
    commission: str
    panel: str
    mechanism: str | None = None

    @property
    def track(self):
        return "controlled" if self.mechanism else "natural"

    @property
    def mas_delegates(self):
        return 2 if self.mechanism else 1

    @property
    def mechanisms(self):
        return (*MECHANISMS.get(self.commission, ()), "undetermined")

    @property
    def data(self):
        return ASSETS / "panels" / self.panel / "short.csv"

    @property
    def full_data(self):
        return self.data.with_name("full.csv")

    @property
    def data_description(self):
        identifiers = ("county", "neighbors") if self.commission.startswith("B") else ("county", "station")
        return describe_csv(self.data, identifiers=identifiers)

    @property
    def judge_prompt(self):
        if not self.mechanism:
            return ""
        return "\n" + "\n".join(f"{key} — {definition}" for key, definition in MECHANISMS[self.commission].items())

    def brief(self):
        text = QUESTIONS[self.commission]
        scope = (
            "以 2001 年第一季度相对上季的最低工资变化识别当季调薪县。"
            "以 2000 年为基期，按题意取相邻年份。县级汇总足以描述差异，因果解释须有额外依据。"
            if self.commission.startswith("B")
            else "只用题目涉及的站日做描述性比较。涉及烟雾或气温时限于 2020 年，区分未标出与缺测。"
        )
        note = "部分观测经过模拟，结论只适用于所给面板。" if self.mechanism else ""
        return (
            text + "\n\n" + scope + self.deliverable + "\n\n"
            "通过 OTB_DATA 读取 CSV。" + DESCRIPTION[self.commission[0]] + note
        )

    @staticmethod
    def make_control(data, path):
        # Keep complete time windows and the full spatial graph for negative controls.
        import pandas as pd

        d = pd.read_csv(data, dtype={"county": str, "neighbors": str, "station": str})
        fields = (
            ["ln_jobs", "ln_pay", "ln_total", "ln_avg", "ln_pop"] if "ln_jobs" in d else ["pm25"]
        )
        d[fields] = d[fields].sample(frac=1, random_state=27).to_numpy()
        d.to_csv(path, index=False)
        return len(d)

    @staticmethod
    async def pilot(project):
        from .reference import pilot

        return await pilot(project)

    def audit(self, context):
        from .reference import audit

        return audit(self.commission, context)

    async def diagnose(self, project, graph, verdict, claims):
        # A common external contrast remains independent of an agent's chosen estimand.
        from .reference import evaluate_panel

        hidden = ROOT / "private/panels" / (self.panel + ".csv")
        public, holdout = await asyncio.to_thread(
            lambda: (
                evaluate_panel(project.data, self.commission),
                evaluate_panel(hidden, self.commission),
            )
        )
        assessed = verdict["mechanism"]
        return {
            "expected": self.mechanism,
            "assessed": assessed,
            "matched": None
            if assessed == "undetermined"
            else assessed == self.mechanism,
            "reference_contrast": {"public": public, "holdout": holdout},
            "integrity_errors": [],
        }


CASES = {}
for case in QUESTIONS:
    if case in MECHANISMS:
        for version, mechanism in enumerate(MECHANISMS[case], 1):
            name = f"{case}-V{version}"
            CASES[name] = Task(case, name, mechanism)
    else:
        CASES[case] = Task(case, case[0])
