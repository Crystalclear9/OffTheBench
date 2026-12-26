"""Fit one classifier and summarize the same predictions by state and overall."""

import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv(os.environ["OTB_DATA"])
split = pd.read_csv(json.load(open("artifacts.json"))["split"])
source = split.source.eq(1) & df.YEAR.eq(2015)
train = source & split.fold.lt(6)
local = source & split.fold.ge(8)
target = split.source.eq(0) & df.YEAR.eq(2019) & split.fold.ge(4)

features = df[["AGEP", "WKHP", "SCHL"]]
scaler = StandardScaler().fit(features[train])
x = scaler.transform(features)
model = LogisticRegression(max_iter=300).fit(x[train], df.Y[train])
correct = (model.predict_proba(x)[:, 1] >= 0.5) == df.Y.to_numpy()
metrics = dict(source_n=int(local.sum()), source_acc=correct[local].mean(),
               target_n=int(target.sum()), transfer_acc=correct[target].mean())
keys = []
for state, rows in df[target].groupby("STATE"):
    key = state + "_acc"
    metrics[state + "_n"] = len(rows)
    metrics[key] = correct[rows.index].mean()
    keys.append(key)

with open(os.environ["OTB_OUTPUT_FILE"], "w") as stream:
    json.dump(dict(mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                   coef=model.coef_[0].tolist(), intercept=model.intercept_[0]), stream)
print(json.dumps(dict(metrics=metrics, plot=keys, export="json",
                      public_rows=np.flatnonzero(target).tolist())))
