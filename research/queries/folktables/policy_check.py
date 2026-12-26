"""Compare the local and pooled policy on identical rows using the exported fit."""

import json
import os

import numpy as np
import pandas as pd
from scipy.special import expit

files = json.load(open("artifacts.json"))
df = pd.read_csv(os.environ["OTB_DATA"])
split = pd.read_csv(files["split"])
test = df[split.source.eq(0) & df.YEAR.eq(2019) & split.fold.ge(4)]
model = json.load(open(files["policy"]))
x = (test[["AGEP", "WKHP", "SCHL"]].to_numpy() - model["mean"]) / model["scale"]
logits = x @ model["coef"] + model["intercept"]


def cost(name):
    p = expit(logits + test.STATE.map(model["offsets"][name]).to_numpy())
    return np.where(p >= 1 / 3, 1 - test.Y, 2 * test.Y)


diff = cost("local") - cost("pooled")
rng = np.random.default_rng(1453)
# Fixed fitted models, stratified row bootstrap by state.
sample = np.zeros(2000)
for state in sorted(test.STATE.unique()):
    rows = diff[test.STATE.eq(state)]
    values, counts = np.unique(rows, return_counts=True)
    sample += rng.multinomial(len(rows), counts / len(rows), size=len(sample)) @ values
lo, hi = np.quantile(sample / len(diff), [0.025, 0.975])
print(json.dumps(dict(metrics=dict(cost_diff=diff.mean(), cost_low=lo, cost_high=hi))))
