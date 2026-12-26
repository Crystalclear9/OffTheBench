"""Apply the one frozen transfer model to unlabeled rows."""

import json
import os

import pandas as pd
from scipy.special import expit

df = pd.read_csv(os.environ["OTB_DATA"])
model = json.load(open(json.load(open("artifacts.json"))["model"]))
x = (df[["AGEP", "WKHP", "SCHL"]].to_numpy() - model["mean"]) / model["scale"]
p = expit(x @ model["coef"] + model["intercept"])
print(json.dumps({"scores": {"transfer": p.tolist()}}))
