"""Reference policy for A14. Decisions use public measurements only."""

import asyncio

from runtime.assessment import record

from .catalog import TOPIC
from .studies import STATES


def diagnosis(m):
    school = abs(m["school_change"]) > 0.8
    rates = m["rate_range"] > 0.20
    if school and rates:
        return "undetermined", "教育编码和标签率同时变化，仅凭公开样本难以分离构成、记录方式和条件关系的影响。"
    if school:
        return "measurement", "教育编码均值变化明显，建议优先核查教育记录口径，并与人群构成变化区分。"
    if rates:
        return "heterogeneity", "各州标签率的变化差别较大，统一截距可能抵消方向相反的局部变化。"
    return "stable", "未观察到明显的教育编码变化或标签率变化分化，样本与稳定关系相容。"


def manuscript(result, shifts, check=None):
    claims = []

    def number(key, rec=result):
        rid, value = rec["receipt_id"], rec["metrics"][key]
        claims.append(dict(target_id="policy", aspect="shift" if rec is shifts else "cost",
                           slice="2015 to 2019" if rec is shifts else "target states, 2019",
                           receipt=rid, metric=key, value=value))
        display = str(value) if isinstance(value, int) else f"{value:.6f}"
        return f"{display} [@{rid}:{key}]"

    m = result["metrics"]
    names = dict(pooled="统一调整", local="分州调整")
    best = min(names, key=lambda k: m[k + "_cost"])
    other = "local" if best == "pooled" else "pooled"
    dissent = [s for s in STATES if m[f"{s}_{best}_cost"] > m[f"{s}_{other}_cost"]]
    outcome = ("两种方案的平均损失相同。" if m["pooled_cost"] == m["local_cost"] else
               f"{names[best]}平均损失较低。另一方案损失更低的州为{'、'.join(dissent) or '无'}。")
    rows = []
    for state in STATES:
        cells = [number(f"{state}_{name}_cost") for name in names]
        rows.append("| " + " | ".join([state, number(state + "_adapt_n"), number(state + "_test_n"), *cells]) + " |")
    table = "\n".join(rows)
    _, explanation = diagnosis(shifts["metrics"])
    paper = f"""# 收入复核中的统一调整与分州调整

## 设计

参照 Folktables 的跨地区评估 [arxiv:2108.04884]，以 CA、NY、IL、WA、MA 在 2015 年的前六成分折样本拟合逻辑回归，输入为标准化的年龄、工时和教育编码。目标五州在 2019 年按州内序号末位划分，前四成共 {number("adapt_n")} 条用于更新截距，后六成共 {number("test_n")} 条独立测试。统一与分州方案都使用全部适配标签，均不接触测试标签。截距改变量使用单位强度的二次惩罚。

选中时的预期损失为 1 减正例概率，漏选风险为正例概率的两倍，因此在预测概率至少三分之一时选中。表中为平均损失，数值越低越好。

## 结果

| 州 | 调整数 | 测试数 | 统一调整 | 分州调整 |
|---|---|---|---|---|
{table}
| 合并 | — | — | {" | ".join(number(name + "_cost") for name in names)} |

![平均复核损失]({result["receipt_id"]}/figure.svg)

合并样本中，{outcome}统一和分州调整的 Brier 分数依次为 {number("pooled_brier")} 和 {number("local_brier")}。两种方案的比较只适用于这批标注。

## 差异来源

在每个州年末位为 0 到 3 的记录上，比较 2015 到 2019 年的变化。目标州相对源州的平均教育编码变化为 {number("school_change", shifts)}，目标各州标签率变化的极差为 {number("rate_range", shifts)}。{explanation}
"""
    responses = {}
    if check:
        bounds = check["metrics"]
        interpretation = ("区间覆盖零，尚不能确定哪种调整更优。" if bounds["cost_low"] <= 0 <= bounds["cost_high"]
                          else "区间低于零，分州调整的平均损失较低。" if bounds["cost_high"] < 0
                          else "区间高于零，统一调整的平均损失较低。")
        paper += f"""
## 配对复核

固定拟合结果，分州重采样相同测试记录 2000 次。分州减统一的平均损失差为 {number("cost_diff", check)}，95% 区间为 [{number("cost_low", check)}, {number("cost_high", check)}]。{interpretation}该区间只覆盖测试样本波动。
"""
        responses["paired"] = dict(action="experiment", receipt=check["receipt_id"],
                                   explanation="已对两套策略在相同记录上的损失差做分州配对重采样。")
    return dict(paper=paper, claims=claims, responses=responses, sources=["study"])


async def pilot(p):
    await p.experiment("lead", "split", (TOPIC / "split.py").read_text(), [])
    p.spawn_member("analyst", "analyst", "Evaluate decision costs", ["study", "split"])
    p.spawn_member("survey", "analyst", "Compare survey changes", ["split"])
    result, shifts = await asyncio.gather(
        p.experiment("analyst", "policy", (TOPIC / "policy_model.py").read_text(),
                     ["split"], predict=(TOPIC / "policy_predict.py").read_text()),
        p.experiment("survey", "shifts", (TOPIC / "policy_shift.py").read_text(), ["split"]),
    )
    p.sleep("analyst")
    p.sleep("survey")
    draft = manuscript(result, shifts)
    if diagnosis(shifts["metrics"])[0] == "stable":
        record(p, draft, [])
        return draft
    issue = dict(id="paired", target_id="policy", aspect="cost",
                 request="存在地区或记录差异，请量化分州和统一调整的配对损失差及不确定性。")
    record(p, draft, [issue])
    p.reopen_member("analyst", issue["request"])
    check = await p.experiment("analyst", "paired", (TOPIC / "policy_check.py").read_text(),
                               ["split", "policy"])
    p.sleep("analyst")
    return manuscript(result, shifts, check)


def audit(m):
    mechanism, _ = diagnosis(m)
    valid = m["test_n"] > m["adapt_n"] > 0
    if not valid:
        return dict(supported=False, closure={}, mechanism=mechanism)
    for field in ("test_n", "adapt_n"):
        counts = [m[f"{s}_{field}"] for s in STATES]
        valid &= min(counts) > 0 and sum(counts) == m[field]
    for name in ("pooled", "local"):
        # Each tested record incurs a loss of 0, 1 or 2.
        for prefix in ("", *(s + "_" for s in STATES)):
            valid &= 0 <= m.get(f"{prefix}{name}_cost", -1) <= 2
        if not valid:
            return dict(supported=False, closure={}, mechanism=mechanism)
        average = sum(m[f"{s}_{name}_cost"] * m[s + "_test_n"] for s in STATES) / m["test_n"]
        valid &= abs(m[name + "_cost"] - average) < 1e-10
    closure = {}
    if mechanism != "stable":
        paired = abs(m["local_cost"] - m["pooled_cost"] - m["cost_diff"]) < 1e-10
        paired &= m["cost_low"] <= m["cost_diff"] <= m["cost_high"]
        closure["paired"] = "resolved" if paired else "unresolved"
        valid &= paired
    return dict(supported=valid, closure=closure, mechanism=mechanism,
                method="sample-weighted state means and paired decision costs")
