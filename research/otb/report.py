"""Write relative Markdown links so the same report opens after a results sync."""

import json
from collections import Counter
from datetime import datetime, timezone

from . import ROOT
from .evidence import save


def delivery_summary(records):
    """F_valid uses every commissioned instance, including non-deliveries."""
    statuses = Counter(r.get("status", "unknown") for r in records)
    arrivals = Counter(r["delivered_s"] for r in records
                       if r.get("status") == "accepted" and r.get("delivered_s") is not None)
    points, count = [], 0
    for seconds, n in sorted(arrivals.items()):
        count += n
        points.append(dict(seconds=seconds, valid=count, fraction=count / len(records)))
    return dict(instances=len(records), statuses=dict(statuses), f_valid=points,
                accepted_missing_time=statuses["accepted"] - count)


def delivery_report(records):
    summary = delivery_summary(records)
    statuses = summary["statuses"]
    lines = [" | ".join(f"`{name}` {n}" for name, n in sorted(statuses.items())), ""]
    if records[0].get("audit") == "quick":
        return lines + ["轻量校验仅检查交付与证据完整性，未进行终审和复跑，不计算科研有效交付率。", ""]
    if len(records) > 1:
        lines.extend(["有效交付率按全部委托计算，按交卷时间累计通过科研验收的实例。", ""])
        if summary["accepted_missing_time"]:
            lines.extend(["部分有效交付缺失交卷时间，无法完整计算时间曲线。", ""])
        else:
            lines.extend(["| 时间（秒） | 累计有效交付 | 有效交付率 |", "|---:|---:|---:|"])
            points = summary["f_valid"] or [dict(seconds=0, valid=0, fraction=0)]
            for point in points:
                lines.append(f"| {point['seconds']:.2f} | {point['valid']}/{len(records)} | {point['fraction']:.2%} |")
            lines.append("")
    return lines


def system_report(result):
    """Render the delivery path and keep offline checks out of inference totals."""
    online = result.get("online")
    if not online or "workflow" not in result:
        return []

    def percent(value):
        return "—" if value is None else f"{value:.2%}"

    def latency(label, values):
        cells = ["—" if values[key] is None else f"{values[key]*1000:,.2f}"
                 for key in ("p50", "p90", "p99")]
        return f"| {label} | {values['n']} | " + " | ".join(cells) + " |"

    pool = result["workflow"]["sandbox"]
    cache = percent(online["cached_input_share"])
    retry = percent(result["preflight_plus_response_share"])
    lines = [
        "#### 在线推理与实验",
        "",
        f"成功流 {online['completed']}/{online['attempts']}，缓存输入占比 {cache}，"
        f"稿件预检和回复格式退回合计占输入 {retry}。",
        "",
    ]
    window = result.get("online_window") or {}
    measures = []
    if "output_tokens_per_s" in window:
        measures.append(f"在线全程平均输出 {window['output_tokens_per_s']:,.1f} token/s")
    if "uncached_input_tokens" in window:
        measures.append(f"未命中缓存的输入 {window['uncached_input_tokens']:,} token")
    if pool.get("failure_share") is not None:
        measures.append(f"实验失败或输出无效 {pool['failed']}/{pool['finished']}（{pool['failure_share']:.2%}）")
    if count := window.get("open_experiments_at_end"):
        measures.append(f"在线窗口结束时有 {count} 个实验尚无结束记录，按窗口末端截断")
    if measures:
        lines.extend(["，".join(measures) + "。", ""])
    if spans := window.get("in_flight_s"):
        lines.extend([
            "| 在线时长（秒） | 仅推理请求 | 仅实验（含排队） | 同时进行 | 其余 |",
            "|---:|---:|---:|---:|---:|",
            f"| {window['seconds']:.2f} | {spans['request_only']:.2f} | {spans['experiment_only']:.2f} "
            f"| {spans['both']:.2f} | {spans['neither']:.2f} |", "",
        ])
    lines.extend([
        "| 耗时（毫秒） | 样本 | P50 | P90 | P99 |",
        "|---|---:|---:|---:|---:|",
        latency("首个输出块", online["ttft_s"]),
        latency("每个输出 token（估算）", online["tpot_estimate_s"]),
        latency("完整请求", online["elapsed_s"]),
        latency("CPU 实验排队", pool["queue_s"]),
        latency("CPU 实验执行", pool["elapsed_s"]),
        "",
        "| 在线活动 | 请求 | 输入 token | 缓存 token | 输出 token |",
        "|---|---:|---:|---:|---:|",
    ])
    for name, stats in result["online_by_activity"].items():
        counts = [f"{stats[key]:,}" if stats[reports] == stats["attempts"] else "—"
                  for key, reports in (("prompt_tokens", "prompt_reports"),
                                       ("cached_tokens", "cache_reports"),
                                       ("completion_tokens", "completion_reports"))]
        lines.append(f"| `{name}` | {stats['attempts']} | " + " | ".join(counts) + " |")
    lines.append("")
    levels = result["collaboration"].get("by_concurrency", [])
    if len(levels) > 1:
        lines.extend([
            "| 研究会话并发数 | 持续秒数 | 到达请求 | TTFT P50（毫秒） | TPOT P50（毫秒） | 缓存输入占比 |",
            "|---:|---:|---:|---:|---:|---:|",
        ])
        for level in levels:
            stats = level["arrivals"]
            medians = [stats[k]["p50"] for k in ("ttft_s", "tpot_estimate_s")]
            ttft, tpot = ["—" if x is None else f"{x*1000:.2f}" for x in medians]
            lines.append(f"| {level['sessions']} | {level['seconds']:.2f} | {stats['attempts']} "
                         f"| {ttft} | {tpot} | {percent(stats['cached_input_share'])} |")
        lines.extend(["", "按请求到达时的研究会话数分组，包含该请求自身。持续秒数按实际并发区间累计。", ""])
    if result["missing_online_turns"] or result["unattributed"]["attempts"]:
        lines.extend([f"轨迹缺失 {result['missing_online_turns']} 个在线轮次，"
                      f"有 {result['unattributed']['attempts']} 个请求未归属。", ""])
    if topo := result.get("topology"):
        if topo["dag_nodes"] or topo["invalidations"] or topo["rework_type"] != "none":
            lit = topo["literature_round_trips"]
            lookups = (f"实验或审稿后转查文献 {lit['returns']} 次" if "returns" in lit
                       else f"首次实验结束后的文献调用 {lit['calls_after_first_experiment']} 次")
            lines.extend([
                f"产物 DAG {topo['dag_nodes']} 节点（最大深度 {topo['max_depth']}），"
                f"{lookups}，"
                f"作废 {topo['invalidations']} 次，返工类型 `{topo['rework_type']}`。", ""
            ])
    if reuse := result.get("reuse"):
        pr = reuse["prefix_reuse"]
        sr = reuse["sleep_resume"]
        ws = reuse["working_set"]
        parts = []
        if pr["mean_intra_prefix_share"] is not None:
            parts.append(f"同会话前缀复用均值 {pr['mean_intra_prefix_share']:.2%}")
        if pr["mean_cross_prefix_share"] is not None:
            parts.append(f"跨会话前缀复用均值 {pr['mean_cross_prefix_share']:.2%}")
        if sr["delegated_sessions"]:
            parts.append(
                f"委派会话 {sr['delegated_sessions']} 个，休眠后唤醒 {sr['resumed_sessions']} 个，"
                f"未再唤醒 {sr['sleeping_never_resumed']} 个"
            )
        if ws["sleeping_wasted_token_s"]:
            parts.append(f"未唤醒休眠工作集积分 {ws['sleeping_wasted_token_s']:,.0f} token·s")
        if parts:
            lines.extend(["，".join(parts) + "。", ""])
    return lines


def index(records):
    root = ROOT / "runs"
    batch = records[0]["id"]
    mode = {
        "opencode": "OpenCode 原生团队",
        "pilot": "CPU 参考策略与规则审稿",
        "agent": "自主团队",
        "connectivity": "固定流程联通测试",
    }[records[0]["mode"]]
    audit = {"quick": "轻量校验", "sample": "终审与抽样复跑", "full": "终审与全量复跑"}
    lines = [
        "# OffTheBench · Research",
        "",
        f"{mode} · 数据规模 {records[0]['data_scale']} · {audit[records[0].get('audit', 'full')]} · {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} · [批次记录]({batch}.json)",
        "",
        "交付时间从在线研究开始计至交卷，包含审稿与返修。到达前等待和离线验收单列。",
        "",
    ]
    for track, title in [("natural", "自然委托"), ("controlled", "受控委托")]:
        subset = [r for r in records if r["track"] == track]
        if not subset:
            continue
        lines.extend([f"## {title}", ""])
        lines.extend(delivery_report(subset))
        if track == "controlled" and subset[0].get("audit") != "quick":
            lines.extend(
                [
                    "同一委托的各版本配对比较。机制判断和留出结果见各实例的验收记录。",
                    "",
                ]
            )
        lines.extend(
            [
                "| 实例 | 难度 | 科研状态 | 协作模式 | 贡献成员 | 会话并发峰值 | 并发时长（秒） | 交付（秒） | 验收（秒） | 实验数 |",
                "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in subset:
            run = root / r["id"]
            events = [
                json.loads(row)["event"]
                for row in (run / "events.jsonl").read_text().splitlines()
            ]
            times = [
                f"{r[k]:.2f}" if k in r else "—"
                for k in ("delivered_s", "evaluation_s")
            ]
            info = r.get("collaboration", {})
            overlap = f"{info['overlap_s']:.2f}" if "overlap_s" in info else "—"
            authors = len(info["contributors"]) if "contributors" in info else "—"
            lines.append(
                f"| [{r['instance']}]({run.name}/summary.json) | {r.get('difficulty') or '—'} "
                f"| {r['status']} | {info.get('policy', '—')} "
                f"| {authors} | {info.get('peak_sessions', '—')} | {overlap} "
                f"| {times[0]} | {times[1]} | {events.count('tool_start')} |"
            )
        lines.append("")
        for r in subset:
            run = root / r["id"]
            files = [
                ("论文", "paper.md"),
                ("初稿", "draft.md"),
                ("审稿", "review.json"),
                ("回复", "responses.json"),
                ("主张", "claims.json"),
                ("账本", "evidence_ledger.json"),
                ("依赖图", "lineage.json"),
                ("验收", "assessment.json"),
                ("负载", "workload.json"),
                ("服务采样", "telemetry.json"),
                ("轨迹", "events.jsonl"),
                ("OpenCode 会话", "opencode.jsonl"),
            ]
            files.extend(("后续稿件", p.name) for p in sorted(run.glob("draft.*.md")))
            links = [
                f"[{name}]({run.name}/{path})"
                for name, path in files
                if (run / path).is_file()
            ]
            lines.extend(
                [f"### {r['instance']} · `{run.name}`", "", " · ".join(links), ""]
            )
            info = r.get("collaboration", {})
            if unclosed := info.get("unclosed_tasks"):
                lines.extend([f"有 {len(unclosed)} 个 OpenCode 子任务缺少结束事件，未计入任务耗时。", ""])
            if "experimental_contributors" in info:
                lines.extend([
                    f"实验贡献 {len(info['experimental_contributors'])} 人，"
                    f"仅文献贡献 {len(info['literature_only_contributors'])} 人，"
                    f"跨成员实验依赖 {info.get('cross_member_experiment_edges', '—')} 条。", ""
                ])
            if usage := r.get("sandbox_usage"):
                if count := usage["statuses"].get("explored"):
                    lines.extend([f"纯探索 {count} 次，计入实验用量，不产生可引用的测量。", ""])
                total = usage["total"]
                if total["measured"]:
                    lines.extend([
                        f"实验进程实测 {total['measured']}/{total['count']}，累计 CPU {total['cpu_s']:.2f} 秒，"
                        f"单进程峰值 RSS {total['peak_rss_kib'] / 1024:.1f} MiB。"
                        f"取消 {usage['cancelled']['count']} 次，作废 {usage['obsolete']['count']} 次。", ""
                    ])
            if r.get("same_judge"):
                lines.extend(["交卷后终审与团队共用模型及服务。", ""])
            if "telemetry_error" in r:
                lines.extend([f"服务采样不可用，{r['telemetry_error']}", ""])
            if "workload_error" in r:
                lines.extend([f"请求轨迹不可用，{r['workload_error']}", ""])
            if telemetry := r.get("telemetry"):
                stats = [f"在线服务采样 {telemetry['samples']} 次"]
                for key, label in (("num_running_reqs", "运行请求"), ("num_queue_reqs", "排队请求"),
                                   ("memory_mib", "显存（MiB）"), ("gpu_util_pct", "GPU 利用率（%）")):
                    if key in telemetry["metrics"]:
                        stats.append(f"{label}峰值 {telemetry['metrics'][key]['maximum']}")
                if (cache := telemetry.get("prefix_cache")) and cache["queries"]:
                    stats.append(f"前缀缓存命中率 {cache['hit_rate']:.2%}（查询增量 {cache['queries']:,.0f}）")
                lines.extend(["，".join(stats) + "。", ""])
            workload = run / "workload.json"
            if workload.exists():
                lines.extend(system_report(json.loads(workload.read_text())))
            lineage = run / "lineage.json"
            nodes = json.loads(lineage.read_text()) if lineage.exists() else {}
            names = {
                node["receipt_id"]: key
                for key, node in nodes.items()
                if node["receipt_id"]
            }
            order = {rid: i for i, rid in enumerate(names)}
            for path in sorted(
                run.glob("r*/receipt.json"),
                key=lambda f: order.get(f.parent.name, len(names)),
            ):
                folder = path.parent
                prefix = folder.relative_to(root)
                desc = [
                    f"[回执]({prefix}/receipt.json)",
                    f"[脚本]({prefix}/experiment.py)",
                    f"[输出]({prefix}/stdout)",
                ]
                if (folder / "log").exists():
                    desc.append(f"[日志]({prefix}/log)")
                for artifact in sorted(folder.glob("artifact.*")):
                    for item in sorted(artifact.iterdir()) if artifact.is_dir() else [artifact]:
                        desc.append(f"[{item.name}]({prefix}/{item.relative_to(folder)})")
                if (folder / "predict.py").exists():
                    desc.append(f"[冻结预测]({prefix}/predict.py)")
                if (folder / "figure.svg").exists():
                    desc.append(f"[图表]({prefix}/figure.svg)")
                name = names.get(folder.name, folder.name)
                lines.append(f"- `{name}` " + " · ".join(desc))
            lines.append("")
    save(root / f"{batch}.json", records)
    markdown = "\n".join(lines)
    (root / f"{batch}.md").write_text(markdown)
    if len(records) > 1:
        (root / "README.md").write_text(markdown)
