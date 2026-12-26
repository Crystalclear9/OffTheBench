"""Create observed and controlled panels from a single draw. Keep audit records outside tool inputs."""

import hashlib

import numpy as np
import pandas as pd

from runtime import ASSETS, ROOT
from runtime.evidence import save


def variants(frame):
    yield "observed", frame
    rng = np.random.default_rng(8217)
    u = rng.uniform(size=len(frame))
    logit = (
        -1.1
        + 0.22 * (frame.SCHL - 17)
        + 0.035 * (frame.AGEP - 40)
        + 0.055 * (frame.WKHP - 40)
        + 0.42 * (frame.MAR == 1)
    )
    stable = frame.assign(Y=(u < 1 / (1 + np.exp(-logit))).astype(int))
    yield "stable", stable
    shift = frame.STATE.isin(["TX", "FL", "GA", "NC"]) & (frame.YEAR >= 2017)
    interaction = shift * np.where(frame.SEX == 2, -1.25, 0.65)
    yield (
        "heterogeneous",
        frame.assign(Y=(u < 1 / (1 + np.exp(-logit - interaction))).astype(int)),
    )
    # Preserve latent outcome while changing the reporting process in a subset.
    measured = stable.copy()
    affected = shift & (frame.WKHP >= 35) & (rng.random(len(frame)) < 0.7)
    measured.loc[affected, "WKHP"] -= 12
    yield "measurement", measured

    # The latent exposure is more frequent in the shifted cells. Neither this draw
    # nor the unperturbed hours enter the released V4 panel.
    exposure = rng.random(len(frame)) < np.where(shift, 0.72, 0.18)
    latent_logit = logit + 0.55 * interaction + 1.3 * (exposure.astype(float) - 0.18)
    latent = measured.assign(Y=(u < 1 / (1 + np.exp(-latent_logit))).astype(int))
    yield "latent", latent
    yield from policy_variants(frame)


def policy_variants(frame):
    """A14 uses a separate paired draw for the decision-cost study."""
    rng = np.random.default_rng(14191)
    u = rng.random(len(frame))
    score = (
        -1.3 + 0.28 * (frame.SCHL - 17) + 0.025 * (frame.AGEP - 40)
        + 0.045 * (frame.WKHP - 40)
    )

    def labels(offset):
        return (u < 1 / (1 + np.exp(-score - offset))).astype(int)

    base = frame.assign(Y=labels(0))
    yield "policy_base", base
    # Opposing local changes can cancel in the pooled calibration curve.
    region = frame.STATE.map({"TX": 1, "GA": 1, "NC": -1, "FL": -1}).fillna(0)
    region *= frame.YEAR.ge(2018)
    yield "policy_rates", frame.assign(Y=labels(1.2 * region))
    affected = region.ne(0) & frame.SCHL.ge(16) & (rng.random(len(frame)) < 0.75)
    school = base.copy()
    school.loc[affected, "SCHL"] -= 3
    yield "policy_school", school
    exposure = rng.random(len(frame)) < np.where(region.ne(0), 0.65, 0.15)
    offset = 0.75 * region + region.ne(0) * (exposure.astype(float) - 0.15)
    yield "policy_mixed", school.assign(Y=labels(offset))


def hidden_signals():
    """Compare aligned holdout rows to V1. These measurements stay with the evaluator."""
    root = ROOT / "private/folktables"
    base = pd.read_csv(root / "stable/data.csv")
    shifted = base.STATE.isin(["TX", "FL", "GA", "NC"]) & base.YEAR.ge(2017)
    comparison = {}
    for panel in ("stable", "heterogeneous", "measurement", "latent"):
        frame = pd.read_csv(root / panel / "data.csv")
        outcome = frame.Y - base.Y
        hours = frame.WKHP - base.WKHP
        comparison[panel] = dict(
            shifted_n=int(shifted.sum()),
            hours_changed=int(hours.ne(0).sum()),
            hours_delta=float(hours[shifted].mean()),
            male_rate_delta=float(outcome[shifted & base.SEX.eq(1)].mean()),
            female_rate_delta=float(outcome[shifted & base.SEX.eq(2)].mean()),
            shifted_labels_changed=int(outcome[shifted].ne(0).sum()),
            other_labels_changed=int(outcome[~shifted].ne(0).sum()),
        )
    base = pd.read_csv(root / "policy_base/data.csv")
    shifted = base.STATE.isin(["TX", "FL", "GA", "NC"]) & base.YEAR.ge(2018)
    for panel in ("policy_base", "policy_rates", "policy_school", "policy_mixed"):
        frame = pd.read_csv(root / panel / "data.csv")
        outcome = frame.Y - base.Y
        school = frame.SCHL - base.SCHL
        comparison[panel] = dict(
            shifted_n=int(shifted.sum()),
            school_changed=int(school.ne(0).sum()),
            school_delta=float(school[shifted].mean()),
            rate_delta_by_state=outcome[shifted].groupby(base.STATE[shifted]).mean().to_dict(),
            shifted_labels_changed=int(outcome[shifted].ne(0).sum()),
            other_labels_changed=int(outcome[~shifted].ne(0).sum()),
        )
    save(root / "signals.json", comparison)


def build():
    frame = pd.read_parquet(ASSETS / "inputs/acs.parquet")
    frame = frame.astype({k: int for k in frame if k != "STATE"})
    assert frame.groupby(["STATE", "YEAR"]).size().tolist() == [3000] * 50
    for case, panel in variants(frame):
        # Select only after generating all labels and perturbations on the original draw.
        public = ASSETS / "folktables" / case
        for path, mask in [
            (public / "short", frame.draw <= 600),
            (public, frame.draw <= 2400),
            (ROOT / "private/folktables" / case, frame.draw > 2400),
        ]:
            path.mkdir(parents=True, exist_ok=True)
            data = path / "data.csv"
            split = panel[mask].drop(columns="draw")
            # Existing runs may still have hard links to the previous snapshot.
            staging = path / "data.csv.tmp"
            split.to_csv(staging, index=False)
            staging.replace(data)
            record = dict(
                sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                rows=len(split),
                counts=split.groupby(["STATE", "YEAR"])
                .Y.agg(["size", "mean"])
                .reset_index()
                .to_dict("records"),
            )
            save(path / "manifest.json", record)
    hidden_signals()


if __name__ == "__main__":
    build()
