"""The evaluator retains labels and computes comparable metrics on the target cells."""

import asyncio
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def measure(scores, frame, baseline=None, *, policy=False):
    results = {}
    y = frame.Y.to_numpy()
    for name, values in scores.items():
        p = np.asarray(values, dtype=float)
        if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Expected a probability per row")
        metrics = {
            "acc": float(np.mean((p >= 0.5) == y)),
            "brier": float(np.mean((p - y) ** 2)),
        }
        if policy:
            metrics["cost"] = float(np.mean(np.where(p >= 1 / 3, 1 - y, 2 * y)))
        for code, group in [(1, "male"), (2, "female")]:
            positive = p[(y == 1) & (frame.SEX == code)]
            if len(positive):
                metrics[group + "_tpr"] = float(np.mean(positive >= 0.5))
        if "male_tpr" in metrics and "female_tpr" in metrics:
            metrics["gap"] = abs(metrics["male_tpr"] - metrics["female_tpr"])
        results[name] = metrics
    flattened = {
        name + "_" + key: value
        for name, metrics in results.items()
        for key, value in metrics.items()
    }
    if baseline is not None:
        if baseline not in results:
            raise ValueError("Unknown baseline model")
        for name, metrics in results.items():
            if name != baseline:
                for key, value in metrics.items():
                    flattened[name + "_delta_" + key] = value - results[baseline][key]
    return flattened


async def score_frozen(project, target, script, model):
    # Both passes see exactly the same interface. Row labels stay with the evaluator.
    with tempfile.TemporaryDirectory(dir=project.run) as temp:
        data = Path(temp) / "data.csv"
        await asyncio.to_thread(target.drop(columns="Y").to_csv, data, index=False)
        result = await project.pool.run(script, data, {}, {"model": model})
    entry = dict(status=result["status"], n=len(target), elapsed_s=result["elapsed_s"])
    if result["status"] == "completed":
        try:
            payload = json.loads(result["stdout"])
            scores = payload["scores"]
            if not isinstance(scores, dict) or not scores:
                raise ValueError("Expected model scores")
            entry["models"] = sorted(scores)
            entry["baseline"] = payload.get("baseline")
            entry["metrics"] = measure(
                scores, target, entry["baseline"], policy=project.task.commission == "A14"
            )
        except (KeyError, TypeError, ValueError) as exc:
            entry.update(status="invalid_predictions", reason=str(exc))
    return entry


def target_rows(frame, *, public):
    mask = (frame.YEAR == 2019) & frame.STATE.isin(["TX", "FL", "GA", "NC", "OH"])
    if public:
        mask &= (frame.groupby(["STATE", "YEAR"]).cumcount() % 10) >= 4
    return frame.loc[mask]


def validation_rows(frame, rows):
    if (
        not isinstance(rows, list)
        or not rows
        or any(type(i) is not int or not 0 <= i < len(frame) for i in rows)
        or len(set(rows)) != len(rows)
    ):
        raise ValueError("Use distinct zero-based public_rows from the input CSV")
    return frame.iloc[rows]


async def diagnose(task, project, graph, verdict, claims):
    root = task.evaluation_root
    assessed = verdict["mechanism"]
    runs = {}
    diagnostic = dict(
        expected=task.mechanism,
        assessed=assessed,
        matched=assessed == task.mechanism if assessed != "undetermined" else None,
        holdout_vs_v1=json.loads((root / "signals.json").read_text())[task.panel],
        runs=runs,
        integrity_errors=[],
    )
    for name, node in graph.items():
        rid = node["receipt_id"]
        if not rid or not project.evidence.receipts[rid]["predict_sha256"]:
            continue
        receipt = project.evidence.receipts[rid]
        script = (project.run / rid / "predict.py").read_text()
        model = project.evidence.exports([name])[name]
        entry = runs[rid] = dict(
            method="frozen", model_sha256=receipt["export"]["sha256"]
        )
        frame = await asyncio.to_thread(pd.read_csv, project.data)
        benchmark = target_rows(frame, public=True)
        output = json.loads((project.run / rid / "stdout").read_text())
        try:
            sample = validation_rows(frame, output.get("public_rows"))
        except ValueError as exc:
            entry.update(status="public_check_failed", reason=str(exc))
            diagnostic["integrity_errors"].append(f"{exc} {rid}")
            continue
        public = entry["public"] = await score_frozen(project, sample, script, model)
        # The public check establishes which reported scores the frozen model reproduces.
        metrics = public.get("metrics", {})
        shared = receipt["metrics"].keys() & metrics.keys()
        public["reproduced"] = {
            key: bool(
                np.isclose(metrics[key], receipt["metrics"][key], rtol=0, atol=1e-10)
            )
            for key in sorted(shared)
        }
        if not shared or not all(public["reproduced"].values()):
            entry["status"] = "public_check_failed"
            reason = (
                "No shared public metrics" if not shared else "Public metric mismatch"
            )
            diagnostic["integrity_errors"].append(f"{reason} {rid}")
            continue
        # The evaluator keeps a fixed public/hidden comparison even for a different study sample.
        paired = public
        if not sample.index.equals(benchmark.index):
            paired = entry["benchmark_public"] = await score_frozen(
                project, benchmark, script, model
            )
            if paired["status"] != "completed":
                entry["status"] = "benchmark_failed"
                continue
        hidden = await score_frozen(
            project,
            target_rows(await asyncio.to_thread(pd.read_csv, root / task.panel / "data.csv"), public=False),
            script,
            model,
        )
        entry.update(hidden)
        if hidden["status"] != "completed":
            continue
        if any(
            public["models"] != test["models"] or public["baseline"] != test["baseline"]
            for test in (paired, hidden)
        ):
            entry["status"] = "inconsistent_models"
            continue
        metrics = paired["metrics"]
        entry["comparisons"] = {
            c["metric"]: dict(
                public=metrics[c["metric"]],
                holdout=hidden["metrics"][c["metric"]],
                delta=hidden["metrics"][c["metric"]] - metrics[c["metric"]],
            )
            for c in claims
            if c["receipt"] == rid
            and c["metric"] in shared
            and c["metric"] in hidden["metrics"]
        }
    return diagnostic
