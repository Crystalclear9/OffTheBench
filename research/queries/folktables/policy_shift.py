"""Separate changes in observed education from changes in label prevalence."""

import json
import os

import pandas as pd

df = pd.read_csv(os.environ["OTB_DATA"])
split = pd.read_csv(json.load(open("artifacts.json"))["split"])
# Diagnosis uses only the adaptation fraction of each survey cell.
sample = df[split.fold.lt(4)]
stats = sample.groupby(["STATE", "YEAR"])[["SCHL", "Y"]].mean()
change = stats.xs(2019, level="YEAR") - stats.xs(2015, level="YEAR")
source = change.index.isin(df.STATE[split.source.eq(1)])
diff = change[~source] - change[source].mean()
metrics = dict(school_change=diff.SCHL.mean(), rate_range=diff.Y.max() - diff.Y.min())
for state, row in diff.iterrows():
    metrics[state + "_rate_change"] = row.Y
    metrics[state + "_school_change"] = row.SCHL
print(json.dumps(dict(metrics=metrics)))
