"""Defaults for a natural research commission with a single public input."""

from pathlib import Path

# Commission-level metadata for selecting and reporting runs. All blinded
# variants share the same decision problem, even if their evidence differs.
DIFFICULTY = {
    "A01": "easy", "A02": "medium", "A03": "medium", "A04": "medium",
    "A05": "hard", "A06": "medium", "A07": "easy", "A08": "medium",
    "A09": "medium", "A10": "medium", "A11": "medium", "A12": "medium",
    "A13": "hard", "A14": "medium",
    "B01": "easy", "B02": "easy", "B03": "easy", "B04": "medium",
    "B05": "medium", "B06": "medium", "B07": "medium", "B08": "medium",
    "B09": "easy", "B10": "medium", "B11": "medium", "B12": "medium",
    "B13": "hard", "B14": "hard",
    "C01": "easy", "C02": "easy", "C03": "medium", "C04": "easy",
    "C05": "easy", "C06": "medium", "C07": "medium", "C08": "medium",
    "C09": "medium", "C10": "hard", "C11": "medium", "C12": "medium",
    "C13": "hard", "C14": "hard",
}


def describe_csv(path, *, identifiers=()):
    with path.open() as data:
        columns = data.readline().strip()
    dtype = f", dtype={dict.fromkeys(identifiers, 'str')!r}" if identifiers else ""
    return (
        f"OTB_DATA is the path to one CSV file. Use pd.read_csv(os.environ['OTB_DATA']{dtype}). "
        f"CSV columns (case sensitive): {columns}"
    )


class ResearchTask:
    commission: str
    data: Path
    data_description: str
    track = "natural"
    mas_delegates = 1
    judge_prompt = ""
    prediction_description = ""

    @property
    def difficulty(self):
        return DIFFICULTY.get(self.commission)

    @property
    def deliverable(self):
        # The team, reviewer and judge receive the same scope in the public brief.
        common = (
            "结合共享文献，提交可复核的研究短文。交代比较口径、有效样本量、关键分母和结论的适用范围。"
        )
        if self.track == "controlled":
            return common + (
                "顺着最影响判断的证据核查，无法区分的解释可保留为未判定。"
                "审稿意见可要求表述修订、局部补实验或上游纠偏重算。"
            )
        return common + "描述样本差异可用点估计。审稿与修订围绕题中判断，无需扩展研究问题。"

    def brief(self) -> str:
        raise NotImplementedError

    @staticmethod
    def method_hints(keys):
        return []
