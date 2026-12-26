"""State-level reference contrasts. The broker appends a call to one study."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(os.environ["OTB_DATA"])
sources = ["CA", "NY", "IL", "WA", "MA"]
targets = ["TX", "FL", "GA", "NC", "OH"]
fold = df.groupby(["STATE", "YEAR"]).cumcount() % 10
early = df.STATE.isin(sources) & df.YEAR.eq(2015)
train = early & fold.lt(8)
origin = early & fold.ge(8)
features = df[["AGEP", "WKHP", "SCHL"]]
x = StandardScaler().fit(features[train]).transform(features)
y = df.Y.to_numpy()
sex = df.SEX.to_numpy()
base = LogisticRegression().fit(x[train], y[train])
score = base.predict_proba(x)[:, 1]
rng = np.random.default_rng(1729)


def accuracy(rows, p=score):
    return np.mean((p[rows] >= 0.5) == y[rows])


def loss(rows, p=score):
    return np.mean((p[rows] - y[rows]) ** 2)


def distance(test, adapt):
    shift = np.linalg.norm(x[adapt].mean(axis=0) - x[train].mean(axis=0))
    return dict(distance=shift), accuracy(origin), accuracy(test)


def diversity(test, adapt):
    groups = [df.index[train & df.STATE.eq(s)][:150] for s in sources]
    mixed = np.concatenate([idx[:30] for idx in groups])

    def evaluate(rows):
        model = LogisticRegression().fit(x[rows], y[rows])
        return model.score(x[test], y[test])

    single = [evaluate(rows) for rows in groups]
    return dict(best_single=max(single)), np.mean(single), evaluate(mixed)


def trees(leaves):
    model = HistGradientBoostingClassifier(max_leaf_nodes=leaves, max_iter=60, random_state=7)
    return model.fit(x[train], y[train]).predict_proba(x)[:, 1]


def complexity():
    shallow, deep = trees(2), trees(16)

    def compare(test, adapt):
        a, b = accuracy(test, shallow), accuracy(test, deep)
        return dict(simple=a, complex=b), accuracy(origin, shallow) - a, accuracy(origin, deep) - b

    return compare


def ranking():
    tree = trees(16)
    selection = df.STATE.isin(targets) & df.YEAR.eq(2019) & fold.lt(4)
    # Both choices are frozen on validation records. Only the upper bound
    # may choose a model on the same observations used to score it.
    shared_tree = accuracy(selection, tree) > accuracy(selection)

    def compare(test, adapt):
        linear_val, tree_val = accuracy(adapt), accuracy(adapt, tree)
        linear_test, tree_test = accuracy(test), accuracy(test, tree)
        return dict(
            val_n=int(adapt.sum()), val_linear=linear_val, val_tree=tree_val,
            shared=tree_test if shared_tree else linear_test,
            local=tree_test if tree_val > linear_val else linear_test,
            hindsight=max(linear_test, tree_test),
        ), linear_test, tree_test

    return compare


def ablation():
    reduced = []
    for column in (1, 2):
        subset = np.delete(x, column, axis=1)
        model = LogisticRegression().fit(subset[train], y[train])
        reduced.append(model.predict_proba(subset)[:, 1])

    def compare(test, adapt):
        previous = df.STATE.isin(df.STATE[test].unique()) & df.YEAR.eq(2015) & fold.ge(4)

        def gain(rows, p):
            return loss(rows, p) - loss(rows)

        hours, school = reduced
        return dict(hours_2015=gain(previous, hours), school_2015=gain(previous, school)), gain(test, hours), gain(test, school)

    return compare


def groups(test, adapt):
    def change(code):
        return accuracy(test & (sex == code)) - accuracy(origin & (sex == code))

    return dict(overall=accuracy(test) - accuracy(origin), male_n=int(sum(test & (sex == 1)))), change(1), change(2)


def precision(test, adapt):
    rates = [accuracy(test & (sex == code)) for code in (1, 2)]
    # Resampling binary correctness within each group is binomial sampling.
    def spread(n):
        a, b = rng.binomial(n, rates, size=(2000, 2)).T
        return np.std((a - b) / n, ddof=1)

    return dict(gap=rates[0] - rates[1]), spread(25), spread(100)


def weighting(test, adapt):
    domain = LogisticRegression(class_weight="balanced").fit(x[train | adapt], adapt[train | adapt])
    w = np.clip(np.exp(domain.decision_function(x[train])), 0.1, 10)
    w /= w.mean()
    model = LogisticRegression().fit(x[train], y[train], sample_weight=w)
    return dict(ess=w.sum() ** 2 / (w @ w)), loss(test), loss(test, model.predict_proba(x)[:, 1])


def calibration_bins(rows):
    p, actual = score[rows], y[rows]
    bins = np.minimum((p * 10).astype(int), 9)
    metrics = {}
    error = 0.0
    for i in range(10):
        mask = bins == i
        metrics[f"bin{i}_n"] = n = int(mask.sum())
        if n:
            metrics[f"bin{i}_pred"] = pred = p[mask].mean()
            metrics[f"bin{i}_rate"] = rate = actual[mask].mean()
            error += n * abs(pred - rate)
    return metrics, error / len(p)


def labels(test, adapt):
    def update(n):
        rows = df.index[adapt][:n]
        # Smooth small-sample event counts before an intercept-only adjustment.
        from scipy.optimize import brentq
        from scipy.special import expit

        logits = base.decision_function(x)
        shift = brentq(lambda b: expit(logits[rows] + b).sum() - y[rows].sum() + b, -30, 30)
        return loss(test, expit(logits + shift))

    baseline, initial, expanded = loss(test), update(20), update(100)
    return dict(unadjusted=baseline, initial_gain=baseline-initial, extra_gain=initial-expanded), initial, expanded


def run(study):
    metrics = {}
    if study is calibration_bins:
        bins, source_ece = calibration_bins(origin)
        metrics["source_n"] = int(origin.sum())
        metrics.update({f"source_{k}": v for k, v in bins.items()})
    for state in targets:
        rows = df.STATE.eq(state) & df.YEAR.eq(2019)
        test, adapt = rows & fold.ge(4), rows & fold.lt(4)
        if study is calibration_bins:
            extra, b = calibration_bins(test)
            extra["bias"] = np.mean(score[test] - y[test])
            a = source_ece
        else:
            extra, a, b = study(test, adapt)
        values = dict(n=int(test.sum()), first=a, second=b, delta=b - a, **extra)
        metrics.update({f"{state}_{key}": value for key, value in values.items()})
    if study is distance:
        priority = max(targets, key=lambda s: metrics[s + "_distance"])
        metrics["missed_loss"] = metrics[priority + "_delta"] - min(metrics[s + "_delta"] for s in targets)
    if "shared" in extra:
        weights = [metrics[s + "_n"] for s in targets]
        for key in ("shared", "local", "hindsight"):
            metrics[key] = np.average([metrics[s + "_" + key] for s in targets], weights=weights)
        metrics["gain"] = metrics["local"] - metrics["shared"]
        metrics["upper_gain"] = metrics["hindsight"] - metrics["shared"]
    plot = {"panels": [dict(kind="bar", labels=targets, title="Paired contrasts",
                            series={"second - first": [s + "_delta" for s in targets]})]}
    print(json.dumps(dict(metrics=metrics, plot=plot)))
