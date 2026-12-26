"""Estimate pooled and local intercepts without touching target test labels."""

import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(os.environ["OTB_DATA"])
split = pd.read_csv(json.load(open("artifacts.json"))["split"])
train = split.source.eq(1) & df.YEAR.eq(2015) & split.fold.lt(6)
target = split.source.eq(0) & df.YEAR.eq(2019)
adapt, test = target & split.fold.lt(4), target & split.fold.ge(4)
features = df[["AGEP", "WKHP", "SCHL"]]
scaler = StandardScaler().fit(features[train])
x = scaler.transform(features)
model = LogisticRegression().fit(x[train], df.Y[train])
logits = model.decision_function(x)
states = sorted(df.STATE[target].unique())


def adjust(rows):
    # L2 regularization keeps the local intercept finite in small samples.
    positives = df.Y[rows].sum()
    return brentq(lambda b: expit(logits[rows] + b).sum() - positives + b, -30, 30)


offsets = {
    "pooled": dict.fromkeys(states, adjust(adapt)),
    "local": {s: adjust(adapt & df.STATE.eq(s)) for s in states},
}
metrics = dict(test_n=int(test.sum()), adapt_n=int(adapt.sum()))
for state in states:
    metrics[state + "_adapt_n"] = int((adapt & df.STATE.eq(state)).sum())
    metrics[state + "_test_n"] = int((test & df.STATE.eq(state)).sum())
y = df.Y[test].to_numpy()
for name, offsets_by_state in offsets.items():
    shift = df.STATE[test].map(offsets_by_state).fillna(0).to_numpy()
    p = expit(logits[test] + shift)
    costs = np.where(p >= 1 / 3, 1 - y, 2 * y)
    metrics[name + "_cost"] = costs.mean()
    metrics[name + "_brier"] = np.mean((p - y) ** 2)
    for state in states:
        metrics[f"{state}_{name}_cost"] = costs[df.STATE[test].eq(state)].mean()
with open(os.environ["OTB_OUTPUT_FILE"], "w") as stream:
    json.dump(dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                   coef=model.coef_[0].tolist(), intercept=model.intercept_[0],
                   offsets=offsets), stream)
print(json.dumps(dict(metrics=metrics, public_rows=np.flatnonzero(test).tolist(),
                      export="json", plot=[k + "_cost" for k in offsets])))
