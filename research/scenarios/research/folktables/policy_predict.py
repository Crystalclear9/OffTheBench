"""Apply fixed intercept adjustments to unlabelled rows."""

import json
import os

import pandas as pd
from scipy.special import expit

df = pd.read_csv(os.environ["OTB_DATA"])
model = json.load(open(json.load(open("artifacts.json"))["model"]))
x = (df[["AGEP", "WKHP", "SCHL"]].to_numpy() - model["mean"]) / model["scale"]
logits = x @ model["coef"] + model["intercept"]
scores = {}
for name, shifts in model["offsets"].items():
    offset = df.STATE.map(shifts).fillna(0).to_numpy()
    scores[name] = expit(logits + offset).tolist()
print(json.dumps(dict(scores=scores, baseline="pooled")))
