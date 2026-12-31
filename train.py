"""Step 4: test the chosen model on hidden airlines, then train it on everything and save it.

Run it:  .venv/bin/python train.py
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
import hashlib

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from clean import never_domestic
from experiments import SHUFFLES, load_table, regional_average, thin_domestic, weights
from score import GOOGLE_GUESS, average_miss

FEATURES = ["distance", "plane_size", "MONTH", "domestic", "towards_home", "region_usual"]
SHAPE = dict(learning_rate=0.08, max_iter=100, max_leaf_nodes=32, min_samples_leaf=500, random_state=0)
# Three models: the guess itself, and the low and high ends of the range.
MODELS = {
    "guess": dict(loss="absolute_error"),
    "low": dict(loss="quantile", quantile=0.1),
    "high": dict(loss="quantile", quantile=0.9),
}
MODEL_FILE = "model.joblib"


def fit(table, rows, kind):
    chosen, w = thin_domestic(table, weights(table, "balanced").to_numpy())
    rows = rows[chosen[rows]]
    model = HistGradientBoostingRegressor(**SHAPE, **MODELS[kind])
    return model.fit(table[FEATURES].to_numpy(float)[rows], table["load_factor"].to_numpy()[rows],
                     sample_weight=w[rows])


def hidden_part(table, kind, shuffle):
    """Guess every airline using models that never saw its family."""
    family, X = table["family"].to_numpy(), table[FEATURES].to_numpy(float)
    out = np.zeros(len(table))
    for train, test in GroupKFold(10, shuffle=True, random_state=shuffle).split(X, groups=family):
        assert not set(family[train]) & set(family[test])
        out[test] = fit(table, train, kind).predict(X[test])
    return out


def extra_width(part, low, high, target=0.80):
    """How much to widen the range so that 80% of rows land inside (can be negative)."""
    outside_by = np.maximum(low - part["load_factor"], part["load_factor"] - high)
    return float(np.quantile(outside_by, target))


def honest_coverage(part, low, high, repeats=200):
    """Set the widening on half of the airline families, check it on the other half."""
    rng, families, inside = np.random.default_rng(0), part["family"].unique(), []
    for _ in range(repeats):
        first = part["family"].isin(rng.permutation(families)[: len(families) // 2]).to_numpy()
        extra = extra_width(part[first], low[first], high[first])
        y = part["load_factor"].to_numpy()[~first]
        inside.append(((y >= low[~first] - extra) & (y <= high[~first] + extra)).mean())
    return float(np.mean(inside)), np.quantile(inside, [0.1, 0.9])


def gain_range(part, ours, theirs, repeats=2000):
    """Re-pick the airline families at random many times: how steady is our gain?"""
    s, y = part["SEATS"].to_numpy(float), part["load_factor"].to_numpy()
    sums = pd.DataFrame({"f": part["family"].to_numpy(), "s": s, "gain": s * (abs(theirs - y) - abs(ours - y))})
    sums = sums.groupby("f").sum().to_numpy()
    picks = np.random.default_rng(0).integers(0, len(sums), (repeats, len(sums)))
    gains = 100 * sums[picks, 1].sum(1) / sums[picks, 0].sum(1)
    return np.quantile(gains, [0.025, 0.975])


if __name__ == "__main__":
    table = load_table()
    jobs = [(kind, s) for kind in MODELS for s in SHUFFLES]
    results = joblib.Parallel(n_jobs=5)(joblib.delayed(hidden_part)(table, k, s) for k, s in jobs)
    hidden = {job: r for job, r in zip(jobs, results)}

    mask = never_domestic(table).to_numpy()
    part = table[mask].reset_index(drop=True)
    y, seats = part["load_factor"], part["SEATS"]
    region = regional_average(part)
    google = average_miss(y, GOOGLE_GUESS, seats)
    print(f"Test airlines: {part['UNIQUE_CARRIER'].nunique()} ({part['family'].nunique()} families), {len(part):,} rows")
    print(f"Google's 83%:      {google:.2f}")
    print(f"Regional average:  {average_miss(y, region, seats):.2f}")
    for s in SHUFFLES:
        ours = hidden["guess", s][mask]
        miss = average_miss(y, ours, seats)
        wins = sum(average_miss(g["load_factor"], ours[g.index], g["SEATS"])
                   < average_miss(g["load_factor"], GOOGLE_GUESS, g["SEATS"])
                   for _, g in part.groupby("UNIQUE_CARRIER"))
        a, b = gain_range(part, ours, GOOGLE_GUESS), gain_range(part, ours, region)
        print(f"Our model, shuffle {s}: {miss:.2f} ({1 - miss / google:.1%} lower), beats 83% on {wins} airlines; "
              f"95% range of gain vs 83% {a[0]:+.2f} to {a[1]:+.2f}, vs region {b[0]:+.2f} to {b[1]:+.2f}")
    mean = np.mean([average_miss(y, hidden["guess", s][mask], seats) for s in SHUFFLES])
    print(f"Our model, average: {mean:.2f} ({1 - mean / google:.1%} lower than Google)")

    low, high = hidden["low", 0][mask], hidden["high", 0][mask]
    print(f"Range before widening: {((y >= low) & (y <= high)).mean():.1%} inside")
    inside, spread = honest_coverage(part, low, high)
    print(f"Range after widening, checked on other airlines: {inside:.1%} inside "
          f"(most splits {spread[0]:.0%} to {spread[1]:.0%})")
    extra = extra_width(part, low, high)
    print(f"Widening used: {100 * extra:+.1f} points each side; typical width {100 * np.mean(high - low + 2 * extra):.0f} points")

    all_miss = average_miss(table["load_factor"], hidden["guess", 0], table["SEATS"])
    home = table["domestic"].to_numpy() == 1
    d = table[home]
    print(f"All airlines: ours {all_miss:.2f}, Google {average_miss(table['load_factor'], GOOGLE_GUESS, table['SEATS']):.2f}")
    print(f"US domestic rows only: ours {average_miss(d['load_factor'], hidden['guess', 0][home], d['SEATS']):.2f}, "
          f"Google {average_miss(d['load_factor'], GOOGLE_GUESS, d['SEATS']):.2f}")

    everything = np.arange(len(table))
    saved = {kind: fit(table, everything, kind) for kind in MODELS}
    usual = table.groupby("home_region")["region_usual"].first().to_dict()
    joblib.dump({"models": saved, "extra": extra, "features": FEATURES, "region_usual": usual}, MODEL_FILE)
    print("Saved", MODEL_FILE, hashlib.sha256(open(MODEL_FILE, "rb").read()).hexdigest())
