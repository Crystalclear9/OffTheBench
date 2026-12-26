"""Evaluate identical predictions against three distinct population denominators."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(os.environ["OTB_DATA"])
train = df.YEAR.le(2017)
test = df.YEAR.eq(2019)
x = df[["AGEP", "WKHP", "SCHL"]]
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(x[train], df.Y[train])
p = model.predict_proba(x[test])[:, 1]
y = df.Y[test].to_numpy()
sex = df.SEX[test].to_numpy()
metrics = {}
for code, group in [(1, "male"), (2, "female")]:
    metrics[group + "_positive_n"] = int(y[sex == code].sum())
    metrics[group + "_n"] = int((sex == code).sum())
    removed = (sex == code) & (p >= 0.35) & (p < 0.65)
    metrics[group + "_removed"] = int(removed.sum())
    metrics[group + "_removed_positive"] = int(y[removed].sum())

for threshold in (35, 50, 65):
    pred = p >= threshold / 100
    rates = []
    for code in [1, 2]:
        g = sex == code
        rates.append(
            np.array(
                [pred[g].mean(), pred[g & (y == 1)].mean(), pred[g & (y == 0)].mean()]
            )
        )
    for metric, gap in zip(("dp", "tpr", "fpr"), abs(rates[0] - rates[1]), strict=True):
        metrics[f"{metric}_{threshold}"] = gap
    metrics[f"acc_{threshold}"] = np.mean(pred == y)

plot = {
    "panels": [
        dict(
            kind="line",
            title="Absolute gaps by threshold",
            labels=["0.35", "0.50", "0.65"],
            series={
                k.upper(): [k + "_" + t for t in ["35", "50", "65"]]
                for k in ["dp", "tpr", "fpr"]
            },
        )
    ]
}
print(json.dumps({"metrics": metrics, "plot": plot}))
