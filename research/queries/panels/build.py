"""Generate matched panels once, then take nested public and independent unit splits."""

import hashlib
import json

import networkx as nx
import numpy as np
import pandas as pd

from runtime import ASSETS, ROOT


def ranks(series):
    return series.map(
        {
            key: int(
                hashlib.sha256(("otb-panel-1/" + key).encode()).hexdigest()[:8], 16
            )
            for key in series.unique()
        }
    )


def labor(d):
    # Keep the policy calendar and geography. Separate a smooth path from new shocks.
    t = d.period - 69
    post = t.ge(0)
    initial = d[d.period.eq(68)].set_index("county")
    changes = d[d.period.eq(69)].set_index("county").ln_min - initial.ln_min
    raised = set(changes[changes > 0.005].index)
    treat = d.county.isin(raised)
    adjacent = (
        d.neighbors.map(lambda s: bool(raised.intersection(s.split("|")))) & ~treat
    )
    rng = np.random.default_rng(613)
    common = 0.003 * t + 0.025 * np.sin(1.57 * t) + rng.normal(0, 0.035, len(d))
    jobs = d.county.map(initial.ln_jobs) + common
    total = d.county.map(initial.ln_total) + 0.003 * t + rng.normal(0, 0.018, len(d))
    for i, delta in enumerate(
        [-0.08 * post, -0.012 * t.clip(-8, 8), -0.08 * t.ge(-2), -0.08 * post], 1
    ):
        yield (
            f"B13-V{i}",
            d.assign(
                ln_jobs=jobs + treat * delta,
                ln_total=total + treat * delta if i == 4 else total,
            ),
        )
    for i, (own, near) in enumerate(
        [(-0.03, 0), (-0.03, 0.07), (-0.10, 0.09), (0.07, 0.07)], 1
    ):
        # Opposite border shocks mimic diversion without assuming job conservation.
        if i == 3:
            recipients = set(d.county[adjacent])
            exposed = d.neighbors.map(
                lambda s, recipients=recipients: bool(
                    recipients.intersection(s.split("|"))
                )
            )
            own = np.where(exposed, own, -0.03)
        shock = (treat | adjacent) * post * 0.07 if i == 4 else 0
        yield (
            f"B14-V{i}",
            d.assign(
                ln_jobs=jobs + post * (own * treat + near * adjacent),
                ln_total=total + shock,
            ),
        )


def air(d):
    rng = np.random.default_rng(614)
    date = pd.to_datetime(d.day)
    year = date.dt.year
    rank = ranks(d.station)
    first = year.groupby(d.station).transform("min")
    station = (rank % 100) / 25
    baseline = (
        7 + station + 1.4 * np.sin(date.dt.dayofyear / 12) + rng.normal(0, 1, len(d))
    )
    for i, delta in enumerate(
        [
            -1.0 * (year - 2016),
            -1.35 * (first - 2016),
            -4 * (year >= 2018) * (rank % 3 != 0),
            -0.8 * (year - 2016)
            + 80 * ((year == 2020) & date.dt.dayofyear.between(245, 254)),
        ],
        1,
    ):
        yield f"C13-V{i}", d.assign(pm25=np.maximum(0.1, baseline + delta))
    # HMS is available only in 2020. Unobserved years retain an independent background.
    smoke = d.hms.fillna(0)
    local = (rank % 11 < 3) * date.dt.dayofyear.between(215, 258) * year.eq(2020) * 38
    for i, delta in enumerate([1.6 * smoke, 0, local, 0.85 * smoke + local], 1):
        yield f"C14-V{i}", d.assign(pm25=baseline + delta)


def write(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False, float_format="%.10g")
    tmp.replace(path)
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "rows": len(frame),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    )


def build():
    for letter, name, unit, variants in [
        ("B", "labor", "county", labor),
        ("C", "air", "station", air),
    ]:
        d = pd.read_parquet(ASSETS / "inputs" / (name + ".parquet")).reset_index(
            drop=True
        )
        rank = ranks(d[unit])
        hidden = rank.mod(5).eq(0)
        small = d.period.between(61, 80) if letter == "B" else rank.mod(7).lt(5)
        if letter == "B":
            # Geography is public, but do not expose the list of held-out units.
            # Assign cross-policy connected components together for spillover estimates.
            w = d.pivot(index="county", columns="period", values="ln_min")
            increase = (w[69] - w[68]) > 0.005
            if increase.groupby(w.index.str[:2]).nunique().max() != 1:
                raise ValueError("The border design requires state-level treatment")
            raised = set(w.index[increase])
            graph = nx.Graph()
            for row in d[d.period.eq(68)].itertuples():
                for neighbor in row.neighbors.split("|"):
                    if neighbor and (row.county in raised) != (neighbor in raised):
                        graph.add_edge(row.county, neighbor)
            components = sorted(nx.connected_components(graph), key=min)
            for i, group in enumerate(components):
                hidden.loc[d.county.isin(group)] = i % 5 == 0
            private = set(d.county[hidden])
            d["neighbors"] = [
                "|".join(c for c in s.split("|") if c and (c in private) == h)
                for s, h in zip(d.neighbors, hidden)
            ]

        def release(key, frame, hidden=hidden, small=small):
            root = ASSETS / "panels" / key
            write(root / "full.csv", frame[~hidden])
            write(root / "short.csv", frame[~hidden & small])

        release(letter, d)
        for key, frame in variants(d):
            release(key, frame)
            write(ROOT / "private/panels" / (key + ".csv"), frame[hidden])
            print(
                key,
                len(frame[~hidden & small]),
                len(frame[~hidden]),
                len(frame[hidden]),
            )


if __name__ == "__main__":
    build()
