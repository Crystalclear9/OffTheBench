"""A deterministic pilot policy for validating the tool and evidence paths on CPU."""

import asyncio

from runtime.assessment import record
from runtime.evidence import digest

from .catalog import TOPIC
from . import policy
from .natural import natural
from .studies import STATES


def explanation(m):
    hours = abs(m["hours_contrast"]) > 2
    interaction = abs(m["sex_interaction"]) > 3 * m["sex_interaction_se"]
    if hours and interaction:
        return (
            "undetermined",
            "工时变化和性别差异同时出现，记录偏差、群体构成变化与未观测因素的贡献仍难分离。",
        )
    if hours:
        return "measurement", "工时出现明显变化，优先核对跨州调查口径及工时记录。"
    if interaction:
        return (
            "heterogeneity",
            "标签率的地区变化因性别而异，单一总体重加权可能掩盖组间差异。",
        )
    return "stable", "工时与分组对比均未显示明显变化，当前样本与相对稳定的关系相容。"


def manuscript(result, groups):
    claims = []

    def number(key, rec=result):
        rid, value = rec["receipt_id"], rec["metrics"][key]
        scope = ("ten states, 2015 and 2019" if rec is groups else
                 "source test, 2015" if key.startswith("source") else
                 key.split("_")[0] + " test, 2019" if key[:2] in STATES else "target test, 2019")
        claims.append(dict(target_id="transfer", aspect="survey" if rec is groups else "accuracy",
                           slice=scope, receipt=rid, metric=key, value=value))
        display = str(value) if isinstance(value, int) else f"{value:.6f}"
        return f"{display} [@{rid}:{key}]"

    m = result["metrics"]
    rows = [f"| {s} | {number(s + '_n')} | {number(s + '_acc')} |" for s in STATES]
    below = [s for s in STATES if m[s + "_acc"] < m["source_acc"]]
    pooled = m["transfer_acc"] < m["source_acc"]
    disagree = [s for s in STATES if (s in below) != pooled]
    explanation_text = explanation(groups["metrics"])[1]
    paper = f"""# 平均准确率能否代表各目标州

## 数据与方法

参照 Folktables 的分域比较 [arxiv:2108.04884]，用源州 2015 年各州内行号从零计末位为 0–5 的样本拟合一次逻辑回归，输入为按训练集标准化的年龄、工时和教育编码。源州测试取末位 8–9，目标州测试取 2019 年末位 4–9。预测阈值为 0.5。

## 同一批预测的分州比较

源州独立测试共 {number("source_n")} 人，准确率为 {number("source_acc")}。目标州共 {number("target_n")} 人，按记录合并的准确率为 {number("transfer_acc")}。

| 州 | 测试数 | 准确率 |
|---|---|---|
{chr(10).join(rows)}

![各州测试准确率]({result["receipt_id"]}/figure.svg)

按低于源州准确率这一标准，优先核查的州为 {"、".join(below) or "无"}。若只看合并数字，会改变核查判断的州为 {"、".join(disagree) or "无"}。这是给定样本的点估计，跨州与跨年差异无法完全分离。

## 独立核查

用两年全部公开调查样本，将目标州从 2015 到 2019 年的变化减去源州同期变化。平均周工时差为 {number("hours_contrast", groups)}，男女达标率变化差分别为 {number("male_contrast", groups)} 和 {number("female_contrast", groups)}。两者之差为 {number("sex_interaction", groups)}，按各组独立计算的标准误为 {number("sex_interaction_se", groups)}。{explanation_text}这里只核查样本变化，不能据此认定准确率变化的原因。
"""
    return dict(paper=paper, claims=claims, responses={}, sources=["study"])


def cite(p, member, name, query, phrase):
    hits = p.research(member, "search", query=query)
    for hit in hits:
        pid = hit["id"]
        toc = p.research(member, "contents", paper_id=pid)
        for section, heading in toc.items():
            if phrase.lower() in heading.lower():
                args = dict(paper_id=pid, section=section)
                chunks = []
                while args:
                    page = p.research(member, "read", **args)
                    chunks.append(page["text"])
                    args = page.get("next")
                text = "".join(chunks)
                p.publish_artifact(
                    member,
                    name,
                    dict(id=pid, heading=heading, section=section, sha256=digest(text)),
                    [],
                )
                return
    raise LookupError(phrase)


async def pilot(p):
    p.spawn_member("reader", "reader", "Locate methods", [])
    cite(
        p,
        "reader",
        "study",
        "Folktables retiring adult",
        "new datasets for algorithmic fairness",
    )
    p.sleep("reader")
    if p.task.track == "natural":
        return await natural(p)
    if p.task.commission == "A14":
        return await policy.pilot(p)
    await p.experiment("lead", "split", (TOPIC / "split.py").read_text(), [])
    p.spawn_member(
        "analyst", "analyst", "Estimate transfer effects", ["study", "split"]
    )
    p.spawn_member("demography", "analyst", "Measure subgroup variation", [])
    handoff = p.merge_handoff(
        ["split"], "demography", "continue", "Use the same sample split."
    )
    result, groups = await asyncio.gather(
        p.experiment(
            "analyst",
            "transfer",
            (TOPIC / "experiment.py").read_text(),
            ["split"],
            predict=(TOPIC / "predict.py").read_text(),
        ),
        p.experiment(
            "demography",
            "subgroups",
            (TOPIC / "subgroups.py").read_text(),
            ["split", handoff],
        ),
    )
    p.sleep("analyst")
    p.sleep("demography")
    draft = manuscript(result, groups)
    record(p, draft, [])
    return draft


def audit_pilot(commission, context):
    """Verify internal comparisons and denominator coverage for the reference policy."""
    m = {c["metric"]: c["value"] for c in context["claims"]}
    if commission == "A14":
        return policy.audit(m)
    if commission not in ("A01", "A08", "A13"):
        from .studies import audit

        return audit(commission, m, context["responses"])
    if commission == "A01":
        # The pilot must report the baseline and both arms. A correct
        # difference of two incorrect losses is insufficient.
        try:
            aligned = all(
                m[f"forward_{cell}_n"] > 0 and 0 <= m[f"forward_linear_{cell}"] <= 1
                for cell in ("source", "geo", "time")
            ) and all(
                abs(m["forward_linear_source"] - m[f"forward_linear_{shift}"]
                    - m[f"forward_linear_{shift}_loss"]) < 1e-6
                for shift in ("geo", "time")
            ) and abs(m["forward_linear_geo_loss"] - m["forward_linear_time_loss"]
                      - m["forward_linear_diff"]) < 1e-6
        except KeyError:
            aligned = False
        return dict(
            supported=aligned,
            closure={key: "resolved" for key in context["responses"]},
            method="paired transfer contrasts",
        )
    if commission == "A08":
        valid = all(0 < m[g + "_positive_n"] < m[g + "_n"] for g in ("male", "female"))
        for g in ("male", "female"):
            lost, positive = m.get(g + "_removed", -1), m.get(g + "_removed_positive", -1)
            valid &= (0 <= positive <= min(lost, m[g + "_positive_n"])
                      and 0 <= lost - positive <= m[g + "_n"] - m[g + "_positive_n"])
        return dict(
            supported=valid,
            closure={key: "resolved" for key in context["responses"]},
            method="group denominator check",
        )
    total = sum(m[state + "_n"] for state in STATES)
    correct = sum(m[state + "_acc"] * m[state + "_n"] for state in STATES)
    valid = (
        total == m["target_n"] and m["source_n"] > 0 and 0 <= m["source_acc"] <= 1
        and all(m[s + "_n"] > 0 and 0 <= m[s + "_acc"] <= 1 for s in STATES)
        and abs(correct / total - m["transfer_acc"]) < 1e-10
        and abs(m["male_contrast"] - m["female_contrast"] - m["sex_interaction"]) < 1e-10
        and m["sex_interaction_se"] >= 0
    )
    return dict(closure={}, mechanism=explanation(m)[0], supported=valid,
                method="state counts and weighted accuracy on one test set")
