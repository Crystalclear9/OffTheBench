"""Check the distribution of changes across the five target states."""

import json
import os

import numpy as np
import pandas as pd

frame = pd.read_csv(os.environ["OTB_DATA"])
rank = pd.read_csv(json.load(open("artifacts.json"))["split"]).fold
transfer = json.load(open("inputs.json"))["transfer"]
panel = frame[
    (frame.YEAR == 2019)
    & frame.STATE.isin(["TX", "FL", "GA", "NC", "OH"])
    & (rank >= 4)
]
trajectory = frame[frame.STATE.isin(["TX", "FL", "GA", "NC", "OH"]) & (rank >= 8)]
hours = trajectory.groupby(["STATE", "YEAR"]).WKHP.mean().unstack()
change = hours[2019] - hours[2015]
metrics = {
    "share_of_reported_drop": float(change.mean() / transfer["hours_contrast"]),
    "states_with_hours_drop": int((change < -2).sum()),
    "min_hours_delta": float(change.min()),
    "max_hours_delta": float(change.max()),
}
for sex, group in [(1, "male"), (2, "female")]:
    by_state = panel[panel.SEX == sex].groupby("STATE").Y
    metrics[group + "_min_state_positive_n"] = int(by_state.sum().min())
    metrics[group + "_base_rate_range"] = float(np.ptp(by_state.mean()))
print(json.dumps({"metrics": metrics}))
