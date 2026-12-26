"""Reference contrasts on a common policy window. Runs in the sandbox and on held-out counties."""

import numpy as np


def study(d, case):
    d = d[d.period.between(61, 80)]
    frame = d.pivot(index="county", columns="period")

    def window(name, start, end):
        return frame[name].loc[:, start:end].mean(axis=1)

    def growth(name, start=69, end=72):
        return window(name, start, end) - window(name, 65, 68)

    def annual(name, q):
        return window(name, q, q + 3) - window(name, q - 4, q - 1)

    raised = (frame.ln_min[69] - frame.ln_min[68]) > 0.005
    neighbors = (
        frame.neighbors[68].fillna("").map(lambda names: set(names.split("|")) - {""})
    )
    near = (
        neighbors.map(lambda ids: bool(ids.intersection(set(raised.index[raised]))))
        & ~raised
    )
    edge = (
        neighbors.map(lambda ids: bool(ids.intersection(set(near.index[near]))))
        & raised
    )
    total = growth("ln_total")
    jobs = growth("ln_jobs")

    def gap(v, a=raised, b=~raised):
        return v[a].mean() - v[b].mean()

    def pair(x, y, a=raised, b=~raised):
        return {
            "first": float(x),
            "second": float(y),
            "delta": float(y - x),
            "left_n": int(a.sum()),
            "right_n": int(b.sum()),
        }

    prior = annual("ln_jobs", 65)
    if case == "B01":
        return pair(jobs[~raised].mean(), jobs[raised].mean(), ~raised, raised)
    if case == "B02":
        return {
            **pair(gap(jobs), gap(jobs, edge, near), edge, near),
            "raised_n": int(raised.sum()), "control_n": int((~raised).sum()),
        }
    if case == "B03":
        return pair(gap(growth("ln_min")), gap(growth("ln_pay")))
    if case == "B04":
        return pair(gap(prior), gap(jobs))
    if case == "B05":
        # Keep treatment and county weights fixed when changing the baseline.
        def quarter(name, base):
            return gap(frame[name][69] - frame[name][base])

        return {
            **pair(gap(jobs), gap(jobs - total)),
            "economy": gap(total),
            "qoq_jobs": quarter("ln_jobs", 68),
            "qoq_economy": quarter("ln_total", 68),
            "qoq_net": quarter("ln_jobs", 68) - quarter("ln_total", 68),
            "yoy_net": quarter("ln_jobs", 65) - quarter("ln_total", 65),
        }
    if case == "B06":
        pay = window("ln_pay", 65, 68)
        low = pay < pay.median()
        return {
            **pair(gap(jobs, raised & low, ~raised & low),
                   gap(jobs, raised & ~low, ~raised & ~low), raised & low, raised & ~low),
            "low_control_n": int((~raised & low).sum()),
            "high_control_n": int((~raised & ~low).sum()),
        }
    if case == "B07":
        return pair(gap(jobs), gap(growth("ln_jobs", 73, 76)))
    if case == "B08":
        weight = np.exp(window("ln_jobs", 65, 68))

        def avg(mask):
            return np.average(jobs[mask], weights=weight[mask])

        return pair(gap(jobs), avg(raised) - avg(~raised))
    if case == "B09":
        return pair(gap(jobs), gap(jobs - growth("ln_pop")))
    if case == "B10":
        return {
            **pair(gap(jobs), gap(growth("ln_pay"))),
            "payroll": gap(jobs + growth("ln_pay")),
        }
    if case == "B11":
        states = frame.state[68]
        all_gap = gap(jobs)
        loo = {s: gap(jobs, raised & states.ne(s), ~raised & states.ne(s))
               for s in states[raised].unique()}
        influential = max(loo, key=lambda s: abs(loo[s] - all_gap))
        return {
            **pair(min(loo.values()), max(loo.values())), "all": all_gap,
            "state_code": int(influential), "without": loo[influential],
            "excluded_n": int((raised & states.eq(influential)).sum()),
            "excluded_mean": jobs[raised & states.eq(influential)].mean(),
            "retained_mean": jobs[raised & states.ne(influential)].mean(),
        }
    if case == "B12":
        changes = frame.ln_min.loc[:, 69:76].diff(axis=1) > 0.005
        repeat = raised & changes.any(axis=1)
        once = raised & ~repeat
        again = changes.loc[repeat].idxmax(axis=1)
        later = growth("ln_jobs", 73, 76)
        return {
            **pair(later[once].mean(), later[repeat].mean(), once, repeat),
            "earliest": int(again.min()), "latest": int(again.max()),
            "year_one": gap(jobs, repeat, once),
        }
    if case == "B13":
        return {
            **pair(jobs[~raised].mean(), jobs[raised].mean(), ~raised, raised),
            "prior": gap(prior),
            "early": gap(window("ln_jobs", 65, 66) - window("ln_jobs", 61, 62)),
            "late": gap(window("ln_jobs", 67, 68) - window("ln_jobs", 63, 64)),
            "economy": gap(total),
            "net": gap(jobs - total),
        }
    if case == "B14":
        far = ~raised & ~near
        return {
            **pair(jobs[far].mean(), jobs[near].mean(), far, near),
            "own": gap(jobs, edge, raised & ~edge),
            "economy": gap(total, near, far),
            "border_n": int(edge.sum()),
            "inside_n": int((raised & ~edge).sum()),
            "prior": gap(prior, near, far),
            "net": gap(jobs - total, near, far),
            "vs_near": gap(jobs, raised, near),
            "vs_far": gap(jobs, raised, far),
        }
    raise KeyError(case)
