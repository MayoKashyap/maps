"""Checkpoint 4b: score the saved model ONCE on airlines from outside the US data.

The rules are in FINAL_TEST_RULES.md. This script never trains anything.
Rehearse with made-up numbers:  .venv/bin/python final_test.py --rehearse
The real thing, once:           .venv/bin/python final_test.py --for-real
"""
import hashlib
import sys

import joblib
import numpy as np
import pandas as pd

from score import GOOGLE_GUESS, average_miss

TEST_FILE = "data/final_test/airlines_outside_us.csv"
IATA_FILE = "data/reference/iata_regional_load_factors.csv"
RELATED = ["Vietnam Airlines", "Scoot", "Shenzhen Airlines"]
GOOD_DISTANCE = ["exact_only_city_pair", "documented_single_route"]


def load_test(rehearse):
    df = pd.read_csv(TEST_FILE, keep_default_na=False, na_values=[""])
    if rehearse:  # replace the truth with noise before anything is computed
        df["passengers"] = (df["seats"] * np.random.default_rng(0).uniform(0.5, 1.0, len(df))).round()
    df["load_factor"] = df["passengers"] / df["seats"]
    print(f"In the file: {df['airline'].nunique()} airlines, {len(df):,} rows")

    df = df[(df["flights"] >= 4) & (df["avg_seats"] >= 30) & (df["seats"] > 0) & (df["passengers"] <= df["seats"])]
    df = df[df.groupby("airline")["seats"].transform("sum") >= 20_000]
    df = df[df["distance_miles"].notna()].reset_index(drop=True)
    print(f"After the rules: {df['airline'].nunique()} airlines, {len(df):,} rows")
    return df


def model_inputs(df, saved):
    df = df.replace({"service_country": {"Korea": "South Korea"}})
    inbound = df["direction"].str.lower().str.startswith("in")
    origin = df["service_country"].where(inbound, "Australia")
    dest = df["service_country"].where(~inbound, "Australia")
    X = pd.DataFrame({
        "distance": df["distance_miles"], "plane_size": df["avg_seats"], "MONTH": df["month"],
        "domestic": 0,
        "towards_home": (dest == df["home_country"]).astype(int) - (origin == df["home_country"]).astype(int),
        "region_usual": df["home_region"].map(saved["region_usual"]),
    })
    assert X.notna().all().all(), X.isna().sum()
    return X[saved["features"]].to_numpy(float)


def report(label, df):
    y, s = df["load_factor"], df["seats"]
    scores = [average_miss(y, df[c], s) for c in ["ours", "google", "region"]]
    print(f"{label:<34} ours {scores[0]:5.2f}   83% {scores[1]:5.2f}   region {scores[2]:5.2f}   "
          f"({df['airline'].nunique()} airlines)")
    return scores


if __name__ == "__main__":
    if sys.argv[1:] not in (["--rehearse"], ["--for-real"]):
        sys.exit(__doc__)
    rehearse = sys.argv[1] == "--rehearse"
    print("REHEARSAL with made-up numbers" if rehearse else "THE REAL TEST")
    print("Model:", hashlib.sha256(open("model.joblib", "rb").read()).hexdigest())
    saved = joblib.load("model.joblib")
    df = load_test(rehearse)
    X = model_inputs(df, saved)
    df["ours"] = saved["models"]["guess"].predict(X)
    df["google"] = GOOGLE_GUESS
    iata = pd.read_csv(IATA_FILE).query("market == 'international'")
    lookup = iata.set_index(["region", "period"])["load_factor_pct"] / 100
    df["region"] = [lookup[r, min(y, 2025)] for r, y in zip(df["home_region"], df["year"])]

    ours, google, region = report("FINAL SCORE", df)
    print("PASS" if ours < min(google, region) else "FAIL: did not beat both")
    report("without related airlines", df[~df["airline"].isin(RELATED)])
    report("well-known distances only", df[df["distance_basis"].isin(GOOD_DISTANCE)])
    low = saved["models"]["low"].predict(X) - saved["extra"]
    high = saved["models"]["high"].predict(X) + saved["extra"]
    print(f"Truth inside our range: {((df['load_factor'] >= low) & (df['load_factor'] <= high)).mean():.1%}")
    rows = []
    for name, g in df.groupby("airline"):
        w = g["seats"]
        rows.append([name, g["passengers"].sum() / w.sum(), np.average(g["ours"], weights=w)]
                    + [average_miss(g["load_factor"], g[c], w) for c in ["ours", "google", "region"]])
    t = pd.DataFrame(rows, columns=["airline", "truth", "our guess", "miss ours", "miss 83%", "miss region"])
    print(f"Beats 83% on {(t['miss ours'] < t['miss 83%']).sum()} and region on "
          f"{(t['miss ours'] < t['miss region']).sum()} of {len(t)} airlines")
    print(t.round(3).to_string(index=False))
