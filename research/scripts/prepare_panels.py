"""Reconstruct the two compact research inputs from pinned public files."""

import hashlib
import itertools
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parents[1]
cache = root / ".cache/bc"
cache.mkdir(parents=True, exist_ok=True)
out = root / "assets/inputs"
out.mkdir(parents=True, exist_ok=True)
sources = json.loads((root / "scripts/panel_sources.json").read_text())


def source(key):
    path = cache / key
    if not path.exists():
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "-o", str(path), sources[key]["url"]],
            check=True,
        )
    if hashlib.sha256(path.read_bytes()).hexdigest() != sources[key]["sha256"]:
        raise ValueError(f"Source hash mismatch for {key}")
    return path


def labor():
    d = pd.read_csv(source("dlr.csv"), dtype={"county_fips": str})
    d = d.rename(
        columns={
            "county_fips": "county",
            "state_fips": "state",
            "lnMW": "ln_min",
            "lnemp_rest_both": "ln_jobs",
            "lnAWW_rest_both": "ln_pay",
            "lnpop": "ln_pop",
            "lnemp_TOT": "ln_total",
            "lnAWW_TOT": "ln_avg",
        }
    )
    assert (
        d.groupby("county").size().eq(66).all()
        and not d.duplicated(["county", "period"]).any()
    )
    # Shared polygon segments, never a single shared point. Include only sampled counties.
    edges = defaultdict(set)
    counties = set(d.county)
    for f in json.loads(source("adj6").read_text())["features"]:
        county = f["id"]
        if county not in counties:
            continue
        g = f["geometry"]
        polygons = (
            g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        )
        for polygon in polygons:
            for ring in polygon:
                for a, b in itertools.pairwise(ring):
                    if a != b:
                        edges[tuple(sorted((tuple(a), tuple(b))))].add(county)
    neighbors = defaultdict(set)
    for group in edges.values():
        for county in group:
            neighbors[county].update(group - {county})
    d["neighbors"] = d.county.map(lambda c: "|".join(sorted(neighbors[c])))
    return d[
        [
            "county",
            "state",
            "period",
            "year",
            "quarter",
            "ln_min",
            "ln_jobs",
            "ln_pay",
            "ln_pop",
            "ln_total",
            "ln_avg",
            "neighbors",
        ]
    ].sort_values(["county", "period"])


def air():
    d = pd.read_csv(
        source("daily_pm_longterm"), dtype={"full_aqs_id": str, "fips": str}
    )
    d = d.rename(
        columns={"full_aqs_id": "station", "fips": "county", "X": "lon", "Y": "lat"}
    )
    date = pd.to_datetime(d.day)
    d = d[
        date.dt.year.between(2016, 2020)
        & date.dt.month.between(6, 10)
        & d.state.isin(["CA", "WA", "OR"])
    ].copy()
    assert not d.duplicated(["station", "day"]).any()
    # Preserve recorded values. Only the reference analysis filters negative observations.
    h = pd.read_csv(source("HMS_county_2020"), dtype={"GEOID": str})
    h = h.drop(columns="County").melt(id_vars="GEOID", var_name="doy", value_name="hms")
    h["day"] = pd.to_datetime("2020" + h.doy.str[1:], format="%Y%j").dt.strftime(
        "%Y-%m-%d"
    )
    # The original authors encode blank HMS cells as no mapped plume in 2020.
    h["hms"] = h.hms.fillna(0)
    w = pd.read_csv(source("new_weather"), dtype={"GEOID": str}).rename(
        columns={"date": "day"}
    )
    for src, cols in [(h, ["hms"]), (w, ["tmmx", "rmax"])]:
        d = d.merge(
            src[["GEOID", "day", *cols]].rename(columns={"GEOID": "county"}),
            how="left",
            on=["county", "day"],
            validate="m:1",
        )
    return d.sort_values(["station", "day"])


if __name__ == "__main__":
    for name, df in [("labor", labor()), ("air", air())]:
        print(name, df.shape, df.isna().sum().to_dict())
        df.to_parquet(out / (name + ".parquet"), index=False)
