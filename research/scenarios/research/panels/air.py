"""Reference PM contrasts. Missing dates are never treated as clean days."""

import pandas as pd


def episode_rates(frame, bridge_missing=False):
    """Split observed high days per 1,000 station-days into frequency and length."""
    high = frame.pm25.gt(35)
    stations = frame.groupby("station")
    gap = stations.day.diff().dt.days
    # A sensitivity check joins two observed highs across one unobserved day.
    # The missing day never counts as an observed high or enters the denominator.
    previous = stations.pm25.shift().gt(35) & gap.le(2 if bridge_missing else 1)
    counts = (high & ~previous).groupby(frame.year).sum()
    rates = 1000 * counts / frame.groupby("year").size()
    length = high.groupby(frame.year).sum() / counts
    f0, f1 = rates[2016], rates[2020]
    d0, d1 = length[2016], length[2020]
    # Symmetric decomposition shares the interaction between both terms.
    return dict(rate16=f0, rate20=f1, duration16=d0, duration20=d1,
                frequency=(f1 - f0) * (d0 + d1) / 2,
                persistence=(d1 - d0) * (f0 + f1) / 2)


def study(d, case):
    d = d[d.pm25 >= 0].copy()
    d.day = pd.to_datetime(d.day)
    d["year"] = d.day.dt.year
    d["weekend"] = d.day.dt.weekday >= 5
    d = d.sort_values(["station", "day"])

    def pair(x, y, a, b):
        return {
            "first": float(x),
            "second": float(y),
            "delta": float(y - x),
            "left_n": int(a),
            "right_n": int(b),
        }

    def compare(x, y):
        return pair(x.mean(), y.mean(), len(x), len(y))

    def ends(frame):
        return frame.loc[frame.year == 2016, "pm25"], frame.loc[
            frame.year == 2020, "pm25"
        ]

    def trend(frame):
        a, b = ends(frame)
        return b.mean() - a.mean()

    x, y = ends(d)
    event = d[d.hms.notna()]
    if case == "C01":
        return pair(y.median() - x.median(), trend(d), len(x), len(y))
    if case == "C02":
        kept_x, kept_y = x[x <= 35], y[y <= 35]
        return {
            **pair(y.mean() - x.mean(), kept_y.mean() - kept_x.mean(),
                   len(x) + len(y), len(kept_x) + len(kept_y)),
            "n16": len(x), "n20": len(y),
            "kept16": len(kept_x), "kept20": len(kept_y),
        }
    if case in ("C03", "C13"):
        means = d.groupby(["station", "year"]).pm25.mean().unstack()
        matched = means.dropna()
        change = matched[2020] - matched[2016]
        m = pair(trend(d), change.mean(), len(means), len(matched))
        if case == "C03":
            equal = means[2020].mean() - means[2016].mean()
            return {
                **m, "equal": equal, "coverage": m["first"] - equal,
                "composition": equal - m["second"],
                "sites16": int(means[2016].count()), "sites20": int(means[2020].count()),
                "n16": len(x), "n20": len(y),
            }
        by_year = matched.mean()
        return {
            **m,
            **{f"fixed_{year}": by_year[year] for year in range(2016, 2021)},
            "lower_n": int(change.lt(0).sum()),
            "falling_n": int(matched.diff(axis=1).iloc[:, 1:].lt(0).all(axis=1).sum()),
            "mid": float((matched[2018] - matched[2017]).median()),
            "break_share": float(((matched[2018] - matched[2017]) < -2.5).mean()),
            "tail": float(y.quantile(0.97) - x.quantile(0.97)),
            "typical": float(change.median()),
            "same_direction_n": int((change * m["first"] > 0).sum()),
            "trimmed": trend(d[d.pm25 <= 35]),
        }
    if case == "C04":
        changes = {
            s: trend(g.assign(pm25=g.pm25.gt(35))) for s, g in d.groupby("state")
        }
        return {
            **pair(min(changes.values()), max(changes.values()), len(x), len(y)),
            **changes,
        }
    if case == "C05":
        groups = event.groupby("hms").pm25
        counts = groups.size()
        return {
            **compare(groups.get_group(0), groups.get_group(27)),
            "light": groups.get_group(5).mean(),
            "medium": groups.get_group(16).mean(),
            "light_n": int(counts[5]),
            "medium_n": int(counts[16]),
            "observed_n": len(event),
        }
    if case == "C06":
        st = event.groupby("station")
        start = event.hms.gt(0) & st.hms.shift().eq(0)
        consecutive = st.day.diff().dt.days.eq(1) & st.day.diff(-1).dt.days.eq(-1)
        rows = start & consecutive
        next_pm = st.pm25.shift(-1)
        continued = st.hms.shift(-1).gt(0)
        return {
            **compare(event.pm25[rows], next_pm[rows]),
            "continued": float(continued[rows].mean()),
            "cleared_n": int((rows & ~continued).sum()),
            "cleared_change": (next_pm - event.pm25)[rows & ~continued].mean(),
            "continued_change": (next_pm - event.pm25)[rows & continued].mean(),
        }
    if case == "C07":
        event = event.dropna(subset=["tmmx"])
        hot = event.tmmx.ge(30)

        def contrast(g):
            return g.pm25[hot.loc[g.index]].mean() - g.pm25[~hot.loc[g.index]].mean()

        clear = event[event.hms == 0]
        return pair(contrast(event), contrast(clear), len(event), len(clear))
    if case == "C08":
        share = d.pm25.gt(35).groupby([d.county, d.day]).agg(["mean", "size"])
        multi = share.loc[share["size"] >= 2, "mean"]
        alerts = multi[multi > 0]
        return {
            **pair(multi.eq(1).mean(), multi.gt(0).mean(), len(multi), len(alerts)),
            "miss_rate": (1 - alerts).mean(),
            "disagreement": alerts.lt(1).mean(),
        }
    if case == "C09":
        return pair(
            d.pm25.mean(),
            d.groupby("county").pm25.mean().mean(),
            len(d),
            d.county.nunique(),
        )
    if case == "C10":
        observed = episode_rates(d)
        bridged = episode_rates(d, bridge_missing=True)
        return {
            **pair(1000 * x.gt(35).mean(), 1000 * y.gt(35).mean(), len(x), len(y)),
            **observed,
            "bridge_frequency": bridged["frequency"],
            "bridge_persistence": bridged["persistence"],
        }
    if case == "C11":

        def weekend(g):
            return g.pm25[g.weekend].mean() - g.pm25[~g.weekend].mean()

        clear = event[event.hms == 0]
        smoke = event[event.hms > 0]
        def within_month(rows):
            days = rows.groupby([rows.day.dt.month, rows.weekend]).pm25.mean().unstack().dropna()
            return days[True] - days[False]

        months = pd.concat([within_month(clear), within_month(smoke)], axis=1).dropna()
        return {
            **pair(weekend(clear), weekend(smoke), len(clear), len(smoke)),
            "months": len(months), "clear_month": months.iloc[:, 0].mean(),
            "smoke_month": months.iloc[:, 1].mean(),
        }
    if case == "C12":
        complete = d.groupby(["station", "year"]).day.transform("size") >= 138
        return {
            **pair((d.pm25 > 35).mean(), (d.pm25[complete] > 35).mean(), len(d), complete.sum()),
            "excluded_rate": d.pm25[~complete].gt(35).mean(),
        }
    if case == "C14":
        heavy = event.hms.eq(27)
        clear = event.hms.eq(0)
        matched = (
            event[heavy | clear]
            .groupby(["station", "hms"])
            .pm25.mean()
            .unstack()
            .dropna()
        )
        gaps = matched[27] - matched[0]
        dispersion = event.groupby(["county", "day"]).pm25.agg(["min", "max", "size"])
        spread = (
            dispersion.loc[dispersion["size"] >= 2, "max"]
            - dispersion.loc[dispersion["size"] >= 2, "min"]
        )
        st = event.groupby("station")
        onset = heavy & st.hms.shift().eq(0) & st.day.diff().dt.days.eq(1)
        return {
            **compare(event.pm25[clear], event.pm25[heavy]),
            "onset": float(st.pm25.diff()[onset].mean()),
            "onsets": int(onset.sum()),
            "matched": gaps.mean(),
            "sites": len(gaps),
            "spread": spread.quantile(0.98),
            "pairs": len(spread),
            "extreme": float((event.pm25[clear] > 35).mean()),
        }
    raise KeyError(case)
