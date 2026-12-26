"""Reference questions, contrasts and interpretation for state-level studies."""

from dataclasses import dataclass

from .catalog import TOPIC


@dataclass(frozen=True)
class Study:
    function: str
    first: str
    second: str
    extra: dict
    design: str
    limit: str


STUDIES = {
    "A02": Study("distance", "源域准确率", "目标准确率", {"distance": "特征距离"},
                 "取适配集与训练集标准化特征均值之差的欧氏长度。比较距离最大的州和准确率下降最多的州。",
                 "均值距离忽略联合分布和标签关系。五个州只够检验这次排查的排序。"),
    "A03": Study("diversity", "单州均值", "五州混合", {"best_single": "单州最高"},
                 "固定 150 条训练记录，分别取一个州的 150 条或五州各 30 条。汇报准确率，标准化使用共同源州特征。",
                 "单州最高值是事后选择的上界。每种组合只做一次抽样，州别效应与抽样波动仍然混合。"),
    "A04": Study("complexity()", "浅树损失", "深树损失", {"simple": "浅树准确率", "complex": "深树准确率"},
                 "同样训练 60 轮直方图梯度提升，分别限制为 2 和 16 个叶节点。损失为源域准确率减目标准确率。",
                 "损失较大可能源于本地起点较高。部署选择还需比较两列目标准确率。"),
    "A05": Study("ranking()", "逻辑回归", "梯度提升",
                 {"val_n": "选型人数", "val_linear": "验证·逻辑回归", "val_tree": "验证·梯度提升",
                  "shared": "总部选择", "local": "本州选择", "hindsight": "事后最优"},
                 "候选模型为逻辑回归和 60 轮、至多 16 个叶节点的梯度提升。用适配集作为验证集，在合并和分州记录上分别选准确率更高的模型，平局选逻辑回归。其余列在独立测试集上计分。",
                 "事后逐州择优是这批测试记录上的上限。部署时未知测试标签，验证样本的排序可能在测试时反转。"),
    "A06": Study("ablation()", "工时 2019", "教育 2019", {"hours_2015": "工时 2015", "school_2015": "教育 2015"},
                 "逐项删除字段后重新拟合，取删减模型减完整模型的 Brier 分数。正值表示保留字段有益。两年均用目标州后六成记录。",
                 "相关字段可能互相替代。结果只描述给定特征集中的增量价值。"),
    "A07": Study("groups", "男性变化", "女性变化", {"overall": "总体变化", "male_n": "男性人数"},
                 "比较目标与源域的准确率之差，分别在全体及各性别内计算。人数列为目标测试记录。",
                 "总体变化还受组别占比变化影响。两期调查对象不同。"),
    "A09": Study("precision", "每组 25 人", "每组 100 人", {"gap": "原始差距"},
                 "以男性减女性的准确率为差距。各组按测试集经验正确率独立做 2000 次二项重采样，比较差距的标准差。",
                 "这项模拟固定模型与经验正确率，仅度量测试样本波动。"),
    "A10": Study("weighting", "原始 Brier", "加权 Brier", {"ess": "有效样本量"},
                 "用等先验域分类器比较每个适配集与训练集，按密度比重训。权重截断到 0.1 至 10 后归一，报告权重和平方除以平方和。",
                 "Brier 越低越好。权重集中会降低有效样本量，特征再平衡无法校正所有条件关系变化。"),
    "A11": Study("calibration_bins", "源域 ECE", "目标 ECE", {"bias": "平均高估量"},
                 "用十个等宽概率区间，按人数加权汇总区间内平均预测概率与正例率之差的绝对值。另报目标平均预测概率减正例率。",
                 "分箱误差受样本数与边界影响。目标平均偏差接近零时，各区间偏差仍可能互相抵消。"),
    "A12": Study("labels", "20 条标签", "100 条标签",
                 {"unadjusted": "无本地标签", "initial_gain": "前 20 条降幅", "extra_gain": "追加 80 条降幅"},
                 "按适配集顺序取嵌套样本，用本地标签只更新对数几率截距，加入系数为 1 的二次惩罚。报告越低越好的 Brier 分数。",
                 "同一批标签只抽取一次。更多标签的平均收益需要重复抽样核验。"),
}

STATES = ("TX", "FL", "GA", "NC", "OH")


def finding(case, m, number):
    def values(key):
        return {s: m[s + "_" + key] for s in STATES}

    d = values("delta")
    if case == "A02":
        distances = values("distance")
        first, worst = max(distances, key=distances.get), min(d, key=d.get)
        return f"按特征距离先查 {first}，实际损失最大的是 {worst}，两者的准确率损失相差 {number('missed_loss')}。"
    if case == "A04":
        conflict = [s for s in STATES if d[s] * (m[s+"_complex"] - m[s+"_simple"]) > 0]
        return "按迁移损失更小与按目标准确率更高选型，结论相反的州为" + ("、".join(conflict) or "无") + "。"
    if case == "A05":
        missed = {s: m[s + "_n"] * (m[s + "_hindsight"] - m[s + "_local"]) for s in STATES}
        largest = [s for s, v in missed.items() if v > 0 and abs(v - max(missed.values())) < 1e-9]
        return (f"相对总部选择，分州选择的准确率收益为 {number('gain')}，"
                f"事后择优的收益上限为 {number('upper_gain')}。"
                f"按与事后最优相比少答对的记录数，差距贡献最大的州为{'、'.join(largest) or '无'}。")
    if case == "A06":
        return "在两年各州均有正增益的字段为" + ("、".join(
            label for key, old, label in [("first", "hours_2015", "工时"), ("second", "school_2015", "教育")]
            if min(*values(key).values(), *values(old).values()) > 0
        ) or "无") + "。"
    if case == "A07":
        divergent = [s for s in STATES if any(m[s+"_overall"] * m[s+"_"+g] < 0 for g in ("first", "second"))]
        return "总体变化与至少一个组方向相反的州为" + ("、".join(divergent) or "无") + "。"
    if case == "A12":
        better = sorted((s for s in STATES if d[s] < 0), key=d.get)
        return "按追加 80 条标注后 Brier 分数的下降幅度，优先追加的州依次为" + ("、".join(better) or "无") + "。"
    study = STUDIES[case]
    greater = [s for s in STATES if d[s] > 0]
    lower = [s for s in STATES if d[s] < 0]
    return (f"比较{study.second}与{study.first}，前者较高的州为" + ("、".join(greater) or "无")
            + "，较低的州为" + ("、".join(lower) or "无") + "。")


def calibration_table(m, number):
    rows = ["| 地区 | 预测区间 | 人数 | 平均预测概率 | 实际达标率 |", "|---|---|---|---|---|"]
    notes = []
    for region in ("source", *STATES):
        label = "源州合并" if region == "source" else region
        counts = {}
        for i in range(10):
            key = f"{region}_bin{i}_"
            interval = f"[{i / 10:.1f}, {(i + 1) / 10:.1f}" + ("]" if i == 9 else ")")
            n = counts[interval] = m[key + "n"]
            pred = number(key + "pred") if n else "—"
            rate = number(key + "rate") if n else "—"
            rows.append(f"| {label} | {interval} | {number(key + 'n')} | {pred} | {rate} |")
        notes.append(label + " " + "、".join(k for k, n in counts.items() if n == min(counts.values())))
    return (
        f"源州独立测试共 {number('source_n')} 人。各地区使用相同区间。\n\n"
        + "\n".join(rows)
        + "\n\n按箱内人数衡量，以下区间的证据最少，最难判断校准情况。空箱无法估计达标率。\n\n"
        + "。".join(notes) + "。"
    )


def manuscript(case, m, number):
    study = STUDIES[case]
    title = (TOPIC / f"{case}.md").read_text().splitlines()[0]
    headings = ["州", "测试数", study.first, study.second, "后者减前者", *study.extra.values()]
    rows = ["| " + " | ".join(headings) + " |", "|" + "---|" * len(headings)]
    for state in STATES:
        cells = [number(state + "_" + k) for k in ("n", "first", "second", "delta", *study.extra)]
        rows.append("| " + " | ".join([state, *cells]) + " |")
    table = "\n".join(rows)
    if case == "A05":
        table += (f"\n\n合并测试准确率按记录等权。总部选择为 {number('shared')}，"
                  f"分州选择为 {number('local')}，事后逐州择优为 {number('hindsight')}。")
    if case == "A11":
        table += "\n\n" + calibration_table(m, number)
    paper = f"""{title}

## 方法

沿用 Folktables 的跨州评估思路 [arxiv:2108.04884]。以 CA、NY、IL、WA、MA 的 2015 年样本为源，每州八成供训练，两成供测试。目标州 2019 年样本中四成供适配，余下六成独立测试。按州年内从零起算的序号末位划分。默认基线为使用标准化年龄、工时与教育编码的逻辑回归，分类阈值为 0.5。

{study.design}

## 结果

{table}

{finding(case, m, number)}

## 适用范围

{study.limit}
"""
    return (paper, "说明各州差值方向不一致时可支持的结论。",
            "各州差值同时出现正负值，合并均值不能直接代表每个州。各项差值均为样本点估计。")


def valid_calibration(m, region, ece):
    total, error = 0, 0.0
    for i in range(10):
        key = f"{region}_bin{i}_"
        n = m.get(key + "n")
        if type(n) is not int or n < 0:
            return False
        if not n:
            if key + "pred" in m or key + "rate" in m:
                return False
            continue
        pred, rate = m.get(key + "pred", -1), m.get(key + "rate", -1)
        upper = (i + 1) / 10
        if not (i / 10 <= pred <= upper and 0 <= rate <= 1) or (i < 9 and pred == upper):
            return False
        total += n
        error += n * abs(pred - rate)
    return total > 0 and total == m.get(region + "_n") and abs(error / total - ece) < 1e-10


def valid_selection(m):
    """Reconstruct the two choices using validation labels only."""
    def pooled(key, weight):
        total = sum(m[f"{s}_{weight}"] for s in STATES)
        return sum(m[f"{s}_{key}"] * m[f"{s}_{weight}"] for s in STATES) / total

    try:
        if any(m[s+"_val_n"] <= 0 or m[s+"_n"] <= 0 for s in STATES):
            return False
        shared_tree = pooled("val_tree", "val_n") > pooled("val_linear", "val_n")
        for s in STATES:
            linear, tree = m[s+"_first"], m[s+"_second"]
            local_tree = m[s+"_val_tree"] > m[s+"_val_linear"]
            if (m[s+"_shared"] != (tree if shared_tree else linear)
                    or m[s+"_local"] != (tree if local_tree else linear)
                    or m[s+"_hindsight"] != max(linear, tree)):
                return False
        return (all(abs(m[k] - pooled(k, "n")) < 1e-10 for k in ("shared", "local", "hindsight"))
                and abs(m["gain"] - (m["local"] - m["shared"])) < 1e-10
                and abs(m["upper_gain"] - (m["hindsight"] - m["shared"])) < 1e-10)
    except KeyError:
        return False


def audit(case, m, responses):
    valid = all(
        m[s + "_n"] > 0
        and abs(m[s + "_second"] - m[s + "_first"] - m[s + "_delta"]) < 1e-10
        for s in STATES
    )
    if case == "A05":
        valid &= valid_selection(m)
    if case == "A11":
        valid &= all(valid_calibration(m, "source", m[s + "_first"])
                     and valid_calibration(m, s, m[s + "_second"]) for s in STATES)
    if case == "A12":
        for state in STATES:
            p = state + "_"
            valid &= (all(p + key in m for key in ("unadjusted", "initial_gain", "extra_gain"))
                      and abs(m[p + "unadjusted"] - m[p + "first"] - m[p + "initial_gain"]) < 1e-10
                      and abs(m[p + "first"] - m[p + "second"] - m[p + "extra_gain"]) < 1e-10)
    return dict(supported=valid, closure={key: "resolved" for key in responses},
                method="state-level paired contrasts")
