"""Compare a geographic and a time shift against the same held-out source."""

import json
import os

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(os.environ["OTB_DATA"])
source = df.STATE.isin(["CA", "NY", "IL", "WA", "MA"])
holdout = df.groupby(["STATE", "YEAR"]).cumcount() % 5 == 4
x = df[["AGEP", "WKHP", "SCHL"]]
train = source & df.YEAR.eq(2015) & ~holdout
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(x[train], df.Y[train])

# Retain the forward linear series from the historical pilot.
metrics = {}
for sample, group in (
    ("source", source & df.YEAR.eq(2015)),
    ("geo", ~source & df.YEAR.eq(2015)),
    ("time", source & df.YEAR.eq(2019)),
):
    test = group & holdout
    metrics[f"forward_{sample}_n"] = int(test.sum())
    metrics[f"forward_linear_{sample}"] = model.score(x[test], df.Y[test])
for shift in ("geo", "time"):
    metrics[f"forward_linear_{shift}_loss"] = metrics["forward_linear_source"] - metrics[f"forward_linear_{shift}"]
metrics["forward_linear_diff"] = metrics["forward_linear_geo_loss"] - metrics["forward_linear_time_loss"]
print(json.dumps({"metrics": metrics, "plot": ["forward_linear_geo_loss", "forward_linear_time_loss"]}))
