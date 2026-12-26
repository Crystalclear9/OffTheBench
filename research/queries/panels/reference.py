"""Blinded reference policy. Its decision rules are never imposed on live submissions."""

import asyncio
import math
from pathlib import Path

from runtime.assessment import record
from runtime.evidence import digest
from runtime.library import paper_citation

from .briefs import QUESTIONS
from .findings import CHECKS, COMPARISONS, EXTRA, interpretation

HERE = Path(__file__).parent
DTYPES = {"county": "str", "neighbors": "str", "station": "str"}
METHODS = {
    "B": "参考平行趋势与敏感性分析的讨论，取 1999–2003 年窗口。2001 年首季最低工资对数增幅超过 0.005 的县归入调薪组。默认以 2001 年减 2000 年的季度对数年均值计算变化，组间差取调薪组减其余县，县等权。",
    "C": "考虑监测偏差和空间数据整合问题，取西部三州 2016–2020 年 6–10 月的非负站日。浓度单位为微克每立方米，以超过 35 定义高污染。默认变化为 2020 年减 2016 年。烟雾与天气仅比较 2020 年有记录的日期。",
}


# Section numbers refer to the pinned shared index. Cite the data origin
# separately from the paper that motivates the comparison.
ORIGINS = {
    "B": (
        "doi:10.1162/rest_a_00039",
        3,
        "县季度面板取自 Dube 等州界研究的复现资料，本文另定对照窗口",
    ),
    "C": (
        "doi:10.1126/sciadv.abi8789",
        6,
        "使用 Zhou 等公开资料中的环境记录，仅分析污染观测",
    ),
}


def readings(case):
    origin = ORIGINS[case[0]]
    if case in {"B01", "B02"}:
        note = (
            "repec:aea:aecrev:v:84:y:1994:i:4:p:772-93",
            2,
            "Card 与 Krueger 比较两州快餐店的设计提供了跨州对照的先例",
        )
    elif case in {"B03", "B06", "B10"}:
        note = (
            "repec:cep:cepdps:dp1531",
            3,
            "Cengiz 等按工资区间研究岗位变化，县均周薪无法恢复这种分布",
        )
    elif case in {"B04", "B13"}:
        note = (
            "1911.12185",
            3,
            "按 Zeldow 与 Hatfield 的讨论，需检查未受干预时两组趋势可比的假设",
        )
    elif case == "B07":
        note = (
            "1804.05785",
            2,
            "Sun 与 Abraham 讨论了事件时间效应异质性，本文仅比较两个固定窗口",
        )
    elif case == "B12":
        note = (
            "1803.09015",
            2,
            "Callaway 与 Sant’Anna 讨论多期处理时点差异，重复调薪另需区分政策次数",
        )
    elif case == "B14":
        note = (
            "2105.03737",
            3,
            "Butts 讨论空间溢出对对照组的影响，邻县因而需要单独检查",
        )
    elif case.startswith("B"):
        note = (
            "2201.01194",
            2,
            "结合 Roth 等对双重差分识别与推断的讨论，将样本构成与比较口径列为解释条件",
        )
    elif case in {"C05", "C06", "C11", "C14"}:
        note = (
            "doi:10.3390/ijerph17218164",
            4,
            "参照 Fadadu 等对卫星烟雾与地面监测的比较，分开记录两种观测",
        )
    elif case in {"C03", "C08", "C12"}:
        note = (
            "doi:10.3390/s20113031",
            4,
            "English 等对社区监测网络的研究提示需要核对站点覆盖和测量条件",
        )
    elif case == "C07":
        note = (
            "doi:10.1029/2024gh001237",
            4,
            "Jones-Ngo 等同时研究高温与烟雾，本文仅比较两种环境条件下的浓度",
        )
    elif case in {"C04", "C09"}:
        note = (
            "doi:10.1021/acs.est.3c05143",
            4,
            "Zhang 等研究人口暴露时结合了多种来源，本文只比较监测站覆盖的地点",
        )
    elif case == "C13":
        note = (
            "doi:10.3390/s20133683",
            4,
            "Delp 与 Singer 研究了光学仪器对烟雾的响应，是否发生仪器更换仍需站点记录",
        )
    else:
        note = (
            "doi:10.1289/ehp15672",
            5,
            "结合 Orr 等对野火颗粒物数据来源的综述，浓度超阈值本身不足以确定污染来源",
        )
    return origin, note


def evaluate_panel(path, commission):
    import pandas as pd

    from . import air, labor

    module = labor if commission.startswith("B") else air
    return module.study(pd.read_csv(path, dtype=DTYPES), commission)


def script(case, sensitivity=False):
    source = "robustness" if sensitivity else "labor" if case.startswith("B") else "air"
    fn = "check" if sensitivity else "study"
    plot = None if sensitivity else ["first", "second"]
    return (
        (HERE / (source + ".py")).read_text()
        + f"""
import os
import pandas as pd
data=pd.read_csv(os.environ["OTB_DATA"],dtype={DTYPES!r})
report({fn}(data,{case!r}),plot={plot!r})
"""
    )


def interpret(case, m):
    # Descriptive effect-size screens for these simulations, not significance tests.
    if case == "B13":
        if abs(m["prior"]) > 0.025:
            if m["late"] < m["early"] - 0.04:
                return "anticipation", "落差在调薪前下半年出现，时间上符合提前反应。"
            if max(m["early"], m["late"]) < -0.02:
                return (
                    "pretrend",
                    "调薪前两个半年已有下行差异，既有趋势可解释部分降幅。",
                )
        elif m["economy"] < -0.04 and abs(m["net"]) < 0.025:
            return (
                "economic_shock",
                "扣除全行业变化后差距很小，共同经济冲击值得优先核查。",
            )
        elif m["delta"] < -0.04 and abs(m["economy"]) < 0.025:
            return (
                "policy_effect",
                "变化集中在调薪后的餐饮岗位，与政策效应相容，仍可能存在同期行业冲击。",
            )
    if case == "B14" and abs(m["prior"]) < 0.04:
        if abs(m["delta"]) < 0.025 and abs(m["own"]) < 0.025:
            return "no_spillover", "邻县未显示明显额外增长，仍不能排除小幅溢出。"
        if m["delta"] > 0.035:
            if m["economy"] > 0.035 and abs(m["net"]) < 0.025:
                return (
                    "regional_shock",
                    "邻县全行业也增长，区域性共同冲击可能污染政策对照。",
                )
            if m["own"] < -0.035:
                return "job_diversion", "边界两侧的相对变化反向，与岗位转移相容。"
            if abs(m["own"]) < 0.025:
                return (
                    "positive_spillover",
                    "邻县相对增长，调薪侧边界未同步损失，符合正向溢出。",
                )
    if case == "C13":
        if m["tail"] > 20 and m["trimmed"] < 0:
            return (
                "extreme_events",
                "高分位上升而去尾后均值下降，极端事件改变了总体判断。",
            )
        if m["break_share"] > 0.4 and m["mid"] < -2:
            return "instrument_break", "多个固定站同时跳变，需核对测量断点。"
        if abs(m["second"]) < 0.5 and m["first"] < -0.5:
            return (
                "network_composition",
                "固定站变化很小，网络构成比普遍改善更能解释下降。",
            )
        if m["second"] < -1 and m["typical"] < -1:
            return "broad_improvement", "固定站平均值与典型站均下降，支持较广泛改善。"
    if case == "C14":
        local = m["spread"] > 15 and m["extreme"] > 0.01
        if m["matched"] > 10 and m["onset"] > 10:
            if local:
                return (
                    "multiple_sources",
                    "烟雾到来时浓度上升，同时存在局地极差与无标记异常，提示多种来源。",
                )
            return (
                "surface_smoke",
                "重烟日同站对比和烟雾到达时的变化一致，支持地面烟雾影响。",
            )
        if abs(m["onset"]) < 5:
            if local:
                return (
                    "local_source",
                    "同县站间分歧大，异常与重烟到达不同步，优先核查局地来源。",
                )
            if abs(m["matched"]) < 5:
                return "aloft", "观测与烟层未触达地面相容，无法直接测定烟层高度。"
    return "undetermined", "现有对比不足以区分竞争解释。"


def manuscript(case, results):
    claims = []
    m = {}
    numbers = {}
    for rec in results:
        rid = rec["receipt_id"]
        for key, value in rec["metrics"].items():
            m[key] = value
            claims.append(
                {
                    "target_id": "comparison",
                    "aspect": "results",
                    "slice": case,
                    "receipt": rid,
                    "metric": key,
                    "value": value,
                }
            )
            display = str(value) if isinstance(value, int) else f"{value:.6f}"
            numbers[key] = f"{display} [@{rid}:{key}]"
    left, right, counts, limit = COMPARISONS[case]
    method = METHODS[case[0]]
    literature = "".join(
        f"{note} {paper_citation(pid)}。" for pid, _, note in readings(case)
    )
    if case in CHECKS:
        literature += "该版本含模拟观测，结果仅描述给定面板。"
    rows = [
        f"| {label} | {numbers[k]} |"
        for k, label in [
            ("first", left),
            ("second", right),
            ("delta", "后者减前者"),
            *EXTRA.items(),
        ]
        if k in m
    ]
    direction = "较高" if m["delta"] > 0 else "较低" if m["delta"] < 0 else "相同"
    conclusion = interpretation(case, m) or f"在本样本中，与{left}相比，{right}{direction}。"
    if case == "C02":
        conclusion = ("剔除高污染日后，平均浓度变化的方向发生逆转。" if m["first"] * m["second"] < 0
                      else "剔除高污染日后，平均浓度变化没有出现正负反转。")
    if case == "C05":
        means = [m[k] for k in ("first", "light", "medium", "second")]
        conclusion = ("从未标出到轻、中、重烟雾，地面平均浓度逐级上升。"
                      if all(a < b for a, b in zip(means, means[1:]))
                      else "地面平均浓度没有随烟雾等级逐级上升。")
    if case in CHECKS:
        rows.append(f"| {CHECKS[case]} | {numbers['robust']} |")
        conclusion = interpretation(case, m) + interpret(case, m)[1]
    table = "\n".join(rows)
    paper = f"""# {QUESTIONS[case]}

## 设计

{literature}{method}样本规模（{counts}）分别为 {numbers["left_n"]}、{numbers["right_n"]}。

## 结果

| 统计量 | 点估计 |
|---|---:|
{table}

![前两项比较]({results[0]["receipt_id"]}/figure.svg)

## 解释

{conclusion}{limit}以上为给定面板的描述性比较，未估计聚类不确定性。
"""
    return {"paper": paper, "claims": claims, "sources": ["methods"], "responses": {}}


def revision(case, m):
    if case == "B05" and m["qoq_net"] * m["second"] < 0:
        return "环比结论只适用于相邻季度，年度报告采用全年对比。异号本身不足以确认季节性或因果关系。"
    if case in CHECKS:
        key = {"B13": "delta", "B14": "delta", "C13": "second", "C14": "onset"}[case]
        if m[key] * m["robust"] < 0:
            return "敏感性比较的方向发生变化，不能将主估计的方向推广到替代口径。"
    if m["first"] * m["second"] < 0:
        return "两项点估计异号，单独采用其中一个方向概括全部结果会遗漏差异。"
    return ""


async def pilot(p):
    case = p.task.commission
    p.spawn_member("reader", "reader", "核对方法文献", [])
    notes = {}
    for pid, section, note in readings(case):
        args = {"paper_id": pid, "section": section}
        pages = []
        while args:
            page = p.research("reader", "read", **args)
            pages.append(page["text"])
            args = page.get("next")
        notes[pid] = {
            "section": section,
            "note": note,
            "sha256": digest("".join(pages)),
        }
    p.publish_artifact("reader", "methods", notes, [])
    p.sleep("reader")
    p.spawn_member("analyst", "analyst", p.brief, ["methods"])
    jobs = [p.experiment("analyst", "comparison", script(case), ["methods"])]
    if case in CHECKS:
        p.spawn_member("sensitivity", "analyst", CHECKS[case], [])
        jobs.append(
            p.experiment("sensitivity", "sensitivity_check", script(case, True), [])
        )
    results = await asyncio.gather(*jobs)
    p.sleep("analyst")
    if case in CHECKS:
        p.sleep("sensitivity")
    draft = manuscript(case, results)
    scope = revision(case, {c["metric"]: c["value"] for c in draft["claims"]})
    issues = (
        [
            {
                "id": "scope",
                "target_id": "comparison",
                "aspect": "scope",
                "request": "请说明异号结果对结论范围的影响。",
            }
        ]
        if scope
        else []
    )
    record(p, draft, issues)
    if not scope:
        return draft
    return dict(
        draft,
        paper=draft["paper"] + "\n" + scope + "\n",
        responses={"scope": {"action": "narrow", "explanation": scope}},
    )


def valid_decomposition(case, m):
    """Check identities used by the CPU pilot, independent of the sign of a result."""
    def close(a, b):
        return math.isclose(a, b, abs_tol=1e-8)

    try:
        if case == "B02":
            return m["left_n"] <= m["raised_n"] and m["right_n"] <= m["control_n"]
        if case == "B05":
            return (close(m["first"] - m["economy"], m["second"])
                    and close(m["qoq_jobs"] - m["qoq_economy"], m["qoq_net"])
                    and "yoy_net" in m)
        if case == "B11":
            weight = m["excluded_n"] / m["left_n"]
            return (0 < weight < 1 and m["without"] in (m["first"], m["second"])
                    and close(m["all"] - m["without"], weight * (m["excluded_mean"] - m["retained_mean"])))
        if case == "B12":
            return 70 <= m["earliest"] <= m["latest"] <= 76 and "year_one" in m
        if case == "B14":
            return close(m["vs_far"] - m["vs_near"], m["delta"])
        if case == "C03":
            return (close(m["equal"] - m["second"], m["composition"])
                    and close(m["first"] - m["equal"], m["coverage"])
                    and m["right_n"] <= min(m["sites16"], m["sites20"]))
        if case == "C06":
            return (close(m["continued"], 1 - m["cleared_n"] / m["left_n"])
                    and close(m["delta"], m["continued"] * m["continued_change"]
                              + (1 - m["continued"]) * m["cleared_change"]))
        if case == "C08":
            return (0 <= m["miss_rate"] <= m["disagreement"] <= 1
                    and close(m["second"] * m["left_n"], m["right_n"])
                    and close(m["second"] * m["disagreement"], m["delta"]))
        if case == "C10":
            return (close(m["first"], m["rate16"] * m["duration16"])
                    and close(m["second"], m["rate20"] * m["duration20"])
                    and close(m["delta"], m["frequency"] + m["persistence"])
                    and close(m["delta"], m["bridge_frequency"] + m["bridge_persistence"]))
        if case == "C12":
            kept = m["right_n"] / m["left_n"]
            return close(m["first"], kept * m["second"] + (1 - kept) * m["excluded_rate"])
        if case == "C13":
            return (close(m["fixed_2020"] - m["fixed_2016"], m["second"])
                    and all(f"fixed_{y}" in m for y in range(2017, 2020))
                    and 0 <= m["falling_n"] <= m["lower_n"] <= m["right_n"])
    except (KeyError, ZeroDivisionError):
        return False
    return True


def audit(commission, context):
    m = {c["metric"]: c["value"] for c in context["claims"]}
    supported = (
        all(math.isfinite(x) for x in m.values())
        and min(m["left_n"], m["right_n"]) > 0
        and math.isclose(m["second"] - m["first"], m["delta"], abs_tol=1e-8)
        and valid_decomposition(commission, m)
    )
    if commission in ("B13", "B14"):
        supported &= math.isclose(m["delta"] - m["economy"], m["net"], abs_tol=1e-8)
        if commission == "B14":
            supported &= min(m["border_n"], m["inside_n"]) > 0
    if commission == "B10":
        supported &= math.isclose(m["payroll"], m["first"] + m["second"], abs_tol=1e-8)
    if commission in ("C03", "C13", "C12", "C02", "C07"):
        supported &= m["right_n"] <= m["left_n"]
    if commission == "C02":
        supported &= (
            all(0 < m.get("kept" + year, 0) <= m.get("n" + year, 0) for year in ("16", "20"))
            and m["left_n"] == m["n16"] + m["n20"]
            and m["right_n"] == m["kept16"] + m["kept20"]
        )
    if commission == "C05":
        counts = [m.get(key, 0) for key in ("left_n", "light_n", "medium_n", "right_n")]
        supported &= ("light" in m and "medium" in m and min(counts) > 0
                      and sum(counts) == m.get("observed_n"))
    if commission == "C13":
        same = m.get("same_direction_n", -1)
        supported &= 0 <= same <= m["right_n"] and same == int(same)
        if m["first"] == 0:
            supported &= same == 0
    if commission == "C14":
        supported &= (
            min(m["pairs"], m["sites"], m["onsets"]) > 0 and 0 <= m["extreme"] <= 1
        )
    if commission == "C08":
        supported &= 0 <= m["first"] <= m["second"] <= 1
    if commission == "C10":
        supported &= min(m["duration16"], m["duration20"]) >= 1
    if commission == "C06":
        supported &= m["left_n"] == m["right_n"] and 0 <= m["continued"] <= 1
    scope = revision(commission, m) if supported else ""
    resolved = not scope or scope in context["paper"]
    result = {
        "supported": bool(supported and resolved),
        "closure": {
            k: "resolved" if resolved else "unresolved" for k in context["responses"]
        },
        "method": "reference panel contrasts and sample coverage",
    }
    if commission in CHECKS:
        result["mechanism"] = interpret(commission, m)[0]
    return result
