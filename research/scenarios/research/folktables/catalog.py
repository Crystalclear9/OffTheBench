"""Only the broker sees the instance mapping. Members receive the brief and data file."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from otb import ASSETS, ROOT
from scenarios.research import ResearchTask, describe_csv

TOPIC = Path(__file__).parent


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
        return 2 if self.track == "controlled" else 1

    @property
    def data(self):
        return self.full_data.parent / "short/data.csv"

    @property
    def full_data(self):
        return ASSETS / "folktables" / self.panel / "data.csv"

    @cached_property
    def data_description(self):
        return describe_csv(self.data)

    @property
    def prediction_description(self):
        if self.track == "natural":
            return ""
        return (
            'Optional Python script. Read the frozen file "model" from artifacts.json '
            'and unlabeled OTB_DATA. Print {"scores":{"model_name":[...]}} with probabilities in row order.'
        )

    @property
    def evaluation_root(self):
        return ROOT / "private/folktables"

    @staticmethod
    def make_control(data, path):
        """Keep all survey cells represented while breaking the label relationship."""
        import pandas as pd

        frame = pd.read_csv(data).iloc[::2].copy()
        frame["Y"] = frame.Y.sample(frac=1, random_state=17).to_numpy()
        frame.to_csv(path, index=False)
        return len(frame)

    @property
    def judge_prompt(self):
        if self.track == "natural":
            return ""
        return """
stable — Differences are consistent with sampling or case mix under a common relationship.
heterogeneity — Conditional outcome patterns vary by region, group or time beyond observed composition.
measurement — The distribution or coding of a recorded feature changes atypically across comparable groups or periods. Different prediction accuracies alone do not establish this.
mixed_latent — Both a measurement change and distinct residual outcome heterogeneity are supported after accounting for that change. The underlying exposure need not be identified."""

    @staticmethod
    async def pilot(project):
        from .reference import pilot

        return await pilot(project)

    def audit(self, context):
        from .reference import audit_pilot

        return audit_pilot(self.commission, context)

    async def diagnose(self, project, graph, verdict, claims):
        from .holdout import diagnose

        return await diagnose(self, project, graph, verdict, claims)

    @staticmethod
    def method_hints(keys):
        hints = []
        if not any(k.endswith("_n") or k == "n" for k in keys):
            hints.append("Report the evaluation sample size.")
        # A gap can compare accuracies across states or groups. Only rates
        # conditioned on the true label need class-specific denominators.
        tokens = {token for key in keys for token in key.lower().replace(".", "_").split("_")}
        positives = {"male_positive_n", "female_positive_n"} <= keys
        if "tpr" in tokens and not positives:
            hints.append("Check coverage and positive denominators for each subgroup.")
        negatives = {"male_negative_n", "female_negative_n"} <= keys
        if "fpr" in tokens and not (negatives or (positives and {"male_n", "female_n"} <= keys)):
            hints.append("Check negative denominators for false-positive comparisons.")
        if any("diff" in k or "delta" in k for k in keys) and not any(
            k.endswith(("_low", "_se")) for k in keys
        ):
            hints.append(
                "Check uncertainty or restrict the interpretation to point estimates."
            )
        return hints

    def brief(self):
        scoring = (
            "本次试点的源州为 CA、NY、IL、WA、MA，其余五州均为目标州。"
            "核查时对照十州从 2015 到 2019 年的样本变化。公开样本的划分方法由团队决定。\n"
            "可选的冻结模型复核由团队自行选取公开测试样本。"
            "训练脚本调用 report(metrics, export=格式, public_rows=测试行号)，按预测顺序列出原始 CSV 从零起算的行号，并报告至少一个对应指标。"
            "predict 按行输出正例概率，可用 baseline 指定对照模型名。"
            "模型名加 _acc、_brier、_male_tpr、_female_tpr 或 _gap 对应准确率、Brier 分数、男女真正率和绝对差。分类阈值为 0.5。"
            if self.track == "controlled"
            else ""
        )
        if self.commission == "A14":
            scoring += "模型名加 _cost 对应按预测概率至少 1/3 选中时的平均损失，误选计 1，漏选计 2。"
        return (
            (TOPIC / f"{self.commission}.md").read_text()
            + "\n"
            + self.deliverable
            + "采用轻量模型和一次固定划分，测试样本与训练、调参样本分开。"
            "复用测试预测做分组或不确定性分析，无需逐州轮训、搜索超参数或重复拟合估计区间。\n\n"
            + (TOPIC / "data.md").read_text()
            + scoring
        )


CASES = {f"A{i:02d}": Task(f"A{i:02d}", "observed") for i in range(1, 13)}
for commission, panels in {
    "A13": ("stable", "heterogeneous", "measurement", "latent"),
    "A14": ("policy_base", "policy_rates", "policy_school", "policy_mixed"),
}.items():
    mechanisms = ("stable", "heterogeneity", "measurement", "mixed_latent")
    for version, (panel, mechanism) in enumerate(zip(panels, mechanisms, strict=True), 1):
        CASES[f"{commission}-V{version}"] = Task(commission, panel, mechanism)
