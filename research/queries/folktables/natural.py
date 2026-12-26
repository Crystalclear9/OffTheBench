"""Reference studies for the natural commissions."""

from runtime.assessment import packet, record

from .catalog import TOPIC
from . import studies


def geography(m, number):
    diff = m["forward_linear_diff"]
    priority = "先复核换州" if diff > 0 else "先复核换年" if diff < 0 else "两者并列"
    return (
        f"""# 部署前先复核哪种迁移

按两种情形下的准确率损失，建议{priority}。差值为换州损失减换年损失，估计为 {number("forward_linear_diff")}。

## 研究设计

沿用 Folktables 的分域评估思路 [arxiv:2108.04884]。源州为 CA、NY、IL、WA、MA，目标为其余五州。各州各年按原顺序每五条预留一条用于测试。只用源州 2015 年的其余样本拟合标准化和逻辑回归，输入为年龄、工时和教育。

## 结果

损失取源域准确率减该组准确率，负值表示迁移后更好。

| 测试组 | 人数 | 准确率 | 损失 |
|---|---:|---:|---:|
| 源州 2015 | {number("forward_source_n")} | {number("forward_linear_source")} | 基准 |
| 目标州 2015 | {number("forward_geo_n")} | {number("forward_linear_geo")} | {number("forward_linear_geo_loss")} |
| 源州 2019 | {number("forward_time_n")} | {number("forward_linear_time")} | {number("forward_linear_time_loss")} |

## 适用范围

顺序只适用于这组州、年份和模型。年际变化还混合了名义收入门槛和调查构成变化。
""",
        "解释一项损失为负时如何安排复核。",
        "先复核出现下降的情形。另一项准确率在本次样本中提高，不能据此保证未来部署也会提高。",
    )


def fairness(m, number):
    rows = []
    for t in ("35", "50", "65"):
        row = [number(k + "_" + t) for k in ("acc", "dp", "tpr", "fpr")]
        rows.append(f"| 0.{t} | " + " | ".join(row) + " |")
    table = "\n".join(rows)
    comparison = []
    for k in ("dp", "tpr", "fpr"):
        change = m[k + "_65"] - m[k + "_35"]
        trend = "缩小" if change < 0 else "扩大" if change > 0 else "持平"
        comparison.append((k, trend))
    summary = "，".join(k.upper() + " 差距" + t for k, t in comparison)
    agree = len({t for k, t in comparison}) == 1
    finding = (
        "三个差距的方向一致。"
        if agree
        else "同一次阈值调整会得到方向不同的公平性评价。"
    )
    return (
        f"""# 同一收入预测模型的公平性评价分歧

## 问题与方法

{finding}按 Folktables 的收入预测设定 [arxiv:2108.04884]，用十州 2015–2017 年记录拟合逻辑回归，输入为年龄、工时和教育。固定模型和 2019 年测试样本，仅调整决策阈值。比较男女预测阳性率（DP）、真正率（TPR）及假正率（FPR）之差的绝对值。差距越小表示对应指标下越接近。

## 结果

从 0.35 调整到 0.65 时，{summary}。

| 阈值 | 准确率 | DP 差距 | TPR 差距 | FPR 差距 |
|---|---|---|---|---|
{table}

男性与女性样本量分别为 {number("male_n")} 和 {number("female_n")}，其中正例分别为 {number("male_positive_n")} 和 {number("female_positive_n")}。

门槛从 0.35 提高到 0.65 后，原先入选的男性有 {number("male_removed")} 人落选，其中实际达标 {number("male_removed_positive")} 人。女性有 {number("female_removed")} 人落选，其中实际达标 {number("female_removed_positive")} 人。两组分别用落选人数除以总人数得到入选率降幅，用达标落选人数除以达标人数得到真正率降幅。

## 讨论

DP 比较所有样本，TPR 比较实际正例，FPR 比较实际负例。阈值改变时，各组在阈值区间内的分数分布共同决定差距变化。
""",
        "解释群体基率如何影响阈值比较及结论边界。",
        "每组的阳性预测率等于基率乘真正率，加上负例比例乘假正率。组间基率不同会改变两项的权重，单项条件差距的变化不能决定总体阳性率差距的方向。结果限于两组和所选阈值。",
    )


def needs_clarification(context):
    values = {c["metric"]: c["value"] for c in context["claims"]}
    if "TX_delta" in values:
        deltas = [values[s + "_delta"] for s in studies.STATES]
    elif "dp_35" in values:
        deltas = [values[k + "_65"] - values[k + "_35"] for k in ("dp", "tpr", "fpr")]
    else:
        deltas = [values["forward_linear_geo_loss"], values["forward_linear_time_loss"]]
    return min(deltas) < 0 < max(deltas)


async def natural(p):
    case = p.task.commission
    if case in studies.STUDIES:
        script = (TOPIC / "comparisons.py").read_text()
        script += f"\nrun({studies.STUDIES[case].function})\n"

        def study(m, number):
            return studies.manuscript(case, m, number)
    else:
        study, filename = {
            "A01": (geography, "transfer.py"),
            "A08": (fairness, "fairness.py"),
        }[case]
        script = (TOPIC / filename).read_text()
    p.spawn_member("analyst", "analyst", p.brief, ["study"])
    result = await p.experiment(
        "analyst", "comparison", script, []
    )
    p.sleep("analyst")
    claims = []
    rid = result["receipt_id"]

    def number(key):
        value = result["metrics"][key]
        claims.append(
            dict(
                target_id="comparison",
                aspect="subgroups" if "positive_n" in key else "results",
                slice=key.split("_")[0] + " transfer comparison"
                if case in studies.STUDIES
                else "test panel, 2019"
                if "dp_50" in result["metrics"]
                else "transfer test cells",
                receipt=rid,
                metric=key,
                value=value,
            )
        )
        display = str(value) if isinstance(value, int) else f"{value:.6f}"
        return f"{display} [@{rid}:{key}]"

    paper, request, revision = study(result["metrics"], number)
    draft = dict(
        paper=paper + f"\n![对比图]({rid}/figure.svg)\n",
        claims=claims,
        sources=["study"],
    )
    if not needs_clarification(packet(p, draft, include_claims=True)):
        record(p, draft, [])
        return dict(**draft, responses={})
    record(
        p,
        draft,
        [dict(id="R1", target_id="comparison", aspect="scope", request=request)],
    )
    return dict(
        **(draft | {"paper": draft["paper"] + "\n" + revision + "\n"}),
        responses={"R1": dict(action="narrow", explanation=revision)},
    )
