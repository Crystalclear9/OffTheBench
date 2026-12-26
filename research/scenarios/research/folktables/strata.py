"""Check whether the regional contrast persists within education strata."""

import json
import os

import pandas as pd

frame = pd.read_csv(os.environ["OTB_DATA"])
split = pd.read_csv(json.load(open("artifacts.json"))["split"])
estimates = []
for mask in [frame.SCHL < 18, frame.SCHL >= 18]:
    cells = frame[mask].groupby([split.source, frame.SEX, frame.YEAR]).Y.mean()
    estimates.append(
        sum(
            (1 - 2 * src)
            * (1 if sex == 1 else -1)
            * (cells[src, sex, 2019] - cells[src, sex, 2015])
            for src in (0, 1)
            for sex in (1, 2)
        )
    )
overall = json.load(open("inputs.json"))["subgroups"]["sex_interaction"]
print(
    json.dumps(
        {
            "metrics": {
                "lower_education": estimates[0],
                "higher_education": estimates[1],
                "same_direction": int(all(value * overall > 0 for value in estimates)),
            }
        }
    )
)
