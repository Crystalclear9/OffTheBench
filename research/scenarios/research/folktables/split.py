"""Materialize one aligned split shared by modelling and subgroup analyses."""

import json
import os

import pandas as pd

df = pd.read_csv(os.environ["OTB_DATA"])
split = pd.DataFrame(
    {
        "source": df.STATE.isin(["CA", "NY", "IL", "WA", "MA"]).astype(int),
        "fold": df.groupby(["STATE", "YEAR"]).cumcount() % 10,
    }
)
split.to_csv(os.environ["OTB_OUTPUT_FILE"], index=False)
print(
    json.dumps(
        {
            "metrics": {"n": len(split), "source_n": int(split.source.sum())},
            "export": "csv",
        }
    )
)
