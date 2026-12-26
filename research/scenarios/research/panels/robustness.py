"""Independent sensitivity measurements for the controlled commissions."""

import pandas as pd


def check(d, case):
    if case.startswith("B"):
        x = d[d.period.between(65, 72)].pivot(index="county", columns="period")
        treated = x.ln_min[69] - x.ln_min[68] > 0.005
        # Use county medians to check whether a few large changes drive the mean.
        if case == "B14":
            ids = set(treated.index[treated])
            near = (
                x.neighbors[68]
                .fillna("")
                .map(lambda s: bool(ids.intersection(s.split("|"))))
            )
            a, b = ~treated & near, ~treated & ~near
        else:
            a, b = treated, ~treated
        change = x.ln_jobs.loc[:, 69:72].mean(axis=1) - x.ln_jobs.loc[:, 65:68].mean(
            axis=1
        )
        return {"robust": change[a].median() - change[b].median()}
    d = d[d.pm25 >= 0].copy()
    if case == "C13":
        # Compare matched months, giving each site the same total weight.
        date = pd.to_datetime(d.day)
        cells = (
            d.groupby(["station", date.dt.month, date.dt.year]).pm25.median().unstack()
        )
        change = (cells[2020] - cells[2016]).dropna().groupby(level=0).mean()
        return {"robust": change.mean()}
    # Compare neighboring days in reverse order to test for persistent local sources.
    x = d[d.hms.notna()].sort_values(["station", "day"]).copy()
    x.day = pd.to_datetime(x.day)
    st = x.groupby("station")
    end = x.hms.eq(0) & st.hms.shift().eq(27) & st.day.diff().dt.days.eq(1)
    return {"robust": -st.pm25.diff()[end].mean()}
