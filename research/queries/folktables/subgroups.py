"""Measure how changes in income rates differ between men and women across regions."""

import json
import os

import numpy as np
import pandas as pd

frame = pd.read_csv(os.environ["OTB_DATA"])
split = pd.read_csv(json.load(open("artifacts.json"))["split"])
# Compare survey composition independently of the predictions.
hours = frame.groupby([split.source, frame.YEAR]).WKHP.mean().unstack()
change = hours[2019] - hours[2015]
metrics = dict(hours_contrast=change[0] - change[1])
variance = 0
for code, group in [(1, "male"), (2, "female")]:
    contrast = 0
    for source in [0, 1]:
        for year in [2015, 2019]:
            y = frame.Y[
                (frame.SEX == code) & (split.source == source) & (frame.YEAR == year)
            ]
            sign = (1 - 2 * source) * (1 if year == 2019 else -1)
            contrast += sign * y.mean()
            variance += y.var() / len(y)
    metrics[group + "_contrast"] = contrast
metrics["sex_interaction"] = metrics["male_contrast"] - metrics["female_contrast"]
metrics["sex_interaction_se"] = float(np.sqrt(variance))
print(json.dumps({"metrics": metrics}))
