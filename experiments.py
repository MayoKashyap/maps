"""Step 4: add one thing at a time and write down the score after each.

Every score hides whole airline families, repeated with 3 different shuffles.
Run it:  .venv/bin/python experiments.py
"""
import os
import sys
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from clean import never_domestic
from facts import add_facts
from prepare import CLEAN_FILE
from score import GOOGLE_GUESS, average_miss

# North American airlines that are not from the US (Canada and Bermuda).
NOT_US = set("07Q AC PD P3 QK RV TS WS WO WG Y9 2T".split())
# Airlines whose busiest US route is not from their real home country.
HOME_FIXES = {"LA": "Chile", "LR": "Costa Rica", "Q6": "Costa Rica", "PY": "Suriname", "N0": "Norway"}
SHUFFLES = [0, 1, 2]
BASE = ["distance", "plane_size", "MONTH", "domestic"]
IATA_FILE = "data/reference/iata_regional_load_factors.csv"


def regional_average(table):
    """The opponent: IATA's average for the airline's home region that year."""
    iata = pd.read_csv(IATA_FILE)
    lookup = iata.set_index(["region", "period", "market"])["load_factor_pct"] / 100
    market = np.where(table["domestic"] == 1, "total", "international")
    return np.array([lookup[key] for key in zip(table["home_region"], table["YEAR"], market)])


def load_table():
    table = add_facts(pd.read_pickle(CLEAN_FILE))
    iata = pd.read_csv(IATA_FILE)
    usual = iata[iata["market"] == "total"].groupby("region")["load_factor_pct"].mean()
    table["region_usual"] = table["home_region"].map(usual)
    table["region_code"] = table["home_region"].astype("category").cat.codes
    # Leaving the airline's own region, or coming home? Told by which end is in the US.
    table["leaving_us"] = (table["origin_country"] == "United States").astype(int)
    # The same idea in a form that works anywhere: +1 flying home, -1 flying away from
    # home, 0 for neither (or for a domestic flight, which is both).
    home = home_country(table)
    table["towards_home"] = (table["dest_country"] == home).astype(int) - (table["origin_country"] == home)
    places = airport_places()
    for end in ["origin", "dest"]:
        table[f"{end}_lat"] = table[end.upper()].map(places["latitude_deg"])
    return table


def home_country(table):
    """US airlines: the US. Everyone else: the other country they fly to and from most."""
    abroad = np.where(table["origin_country"] == "United States", table["dest_country"], table["origin_country"])
    seats = table.assign(abroad=abroad).query("abroad != 'United States'")
    seats = seats.groupby(["UNIQUE_CARRIER", "abroad"])["SEATS"].sum().reset_index()
    top = seats.sort_values("SEATS").drop_duplicates("UNIQUE_CARRIER", keep="last")
    home = table["UNIQUE_CARRIER"].map(top.set_index("UNIQUE_CARRIER")["abroad"])
    home = table["UNIQUE_CARRIER"].map(HOME_FIXES).fillna(home)
    us_airline = (table["home_region"] == "North America") & ~table["UNIQUE_CARRIER"].isin(NOT_US)
    return home.mask(us_airline, "United States")


def airport_places():
    """Latitude and longitude of every airport with a 3-letter code (from OurAirports)."""
    airports = pd.read_csv("data/reference/ourairports.csv", keep_default_na=False)
    airports = airports[(airports["iata_code"].str.len() == 3) & (airports["type"] != "closed")]
    return airports.drop_duplicates("iata_code").set_index("iata_code")


def weights(table, style):
    seats = table["SEATS"]
    if style == "seats":
        return seats
    total = seats.groupby(table["family"]).transform("sum")
    # "balanced": a huge airline still counts for more, but does not drown the rest.
    return seats / np.sqrt(total) if style == "balanced" else seats / total


def thin_domestic(table, w, keep=0.1):
    """Three quarters of the rows are US domestic. For quick experiments, train on a
    random tenth of them, each counting ten times, so their total say is unchanged."""
    domestic = table["domestic"].to_numpy() == 1
    chosen = ~domestic | (np.random.default_rng(0).random(len(table)) < keep)
    return chosen, np.where(domestic, w / keep, w)


def hidden_guesses(table, features, shuffle, style="seats", quick=True, **settings):
    """Guesses for the test airlines (the ones that never fly within the US)."""
    guesses = np.full(len(table), np.nan)
    w = weights(table, style).to_numpy()
    chosen, w = thin_domestic(table, w) if quick else (np.ones(len(table), bool), w)
    wanted = never_domestic(table).to_numpy()
    X, y, family = table[features].to_numpy(float), table["load_factor"].to_numpy(), table["family"].to_numpy()
    for train, test in GroupKFold(10, shuffle=True, random_state=shuffle).split(X, groups=family):
        assert not set(family[train]) & set(family[test])
        train, test = train[chosen[train]], test[wanted[test]]
        model = HistGradientBoostingRegressor(random_state=0, **settings)
        guesses[test] = model.fit(X[train], y[train], sample_weight=w[train]).predict(X[test])
    return guesses


def one_score(table, mask, shuffle, features, options):
    guess = hidden_guesses(table, features, shuffle, **options)
    part = table[mask]
    return average_miss(part["load_factor"], guess[mask], part["SEATS"])


def compare(table, plan):
    mask = never_domestic(table).to_numpy()
    jobs = [(name, s, f, o) for name, f, o in plan for s in SHUFFLES]
    scores = Parallel(n_jobs=5, return_as="generator")(delayed(one_score)(table, mask, s, f, o) for _, s, f, o in jobs)
    for name, _, _ in plan:
        three = [next(scores) for _ in SHUFFLES]
        print(f"{name:<44}{np.mean(three):6.2f}   ({' '.join(f'{x:.2f}' for x in three)})", flush=True)


# Small trees and small steps. "median" aims at the average miss directly, but is slower.
MEAN = dict(style="balanced", learning_rate=0.04, max_iter=200, max_leaf_nodes=8, min_samples_leaf=500)
MEDIAN = dict(MEAN, loss="absolute_error")
LATS = ["origin_lat", "dest_lat"]

HOME = BASE + ["towards_home"]
REGION = HOME + ["region_usual"]
FAST = dict(MEDIAN, learning_rate=0.08, max_iter=100)
PLANS = {
    "one-at-a-time": [
        ("small median trees", BASE, MEDIAN),
        ("  + budget", BASE + ["budget"], MEDIAN),
        ("  + holiday", BASE + ["holiday"], MEDIAN),
        ("  + region's usual fullness", BASE + ["region_usual"], MEDIAN),
        ("  + region label", BASE + ["region_code"], MEDIAN),
        ("  + leaving the US", BASE + ["leaving_us"], MEDIAN),
    ],
    "size": [
        ("16 leaves, fast (control)", REGION, dict(FAST, max_leaf_nodes=16)),
        ("32 leaves, fast", REGION, dict(FAST, max_leaf_nodes=32)),
        ("64 leaves, fast", REGION, dict(FAST, max_leaf_nodes=64)),
        ("32 leaves, fast + budget", REGION + ["budget"], dict(FAST, max_leaf_nodes=32)),
        ("32 leaves, fast + holiday", REGION + ["holiday"], dict(FAST, max_leaf_nodes=32)),
        ("32 leaves, fast, without region", HOME, dict(FAST, max_leaf_nodes=32)),
    ],
    "median-1": [
        ("median, home", HOME, MEDIAN),
        ("median, home + region's usual", HOME + ["region_usual"], MEDIAN),
        ("median, home + region label", HOME + ["region_code"], MEDIAN),
    ],
    "median-2": [
        ("median, home + region's usual + budget", HOME + ["region_usual", "budget"], MEDIAN),
        ("median, home + region's usual, by seats", HOME + ["region_usual"], dict(MEDIAN, style="seats")),
        ("median, home + region's usual, 16 leaves", HOME + ["region_usual"], dict(MEDIAN, max_leaf_nodes=16)),
    ],
    "weights": [
        ("basic facts, default tree", BASE, {}),
        ("  families balanced", BASE, dict(style="balanced")),
        ("  families equal", BASE, dict(style="equal")),
        ("small trees, seats", BASE, dict(MEAN, style="seats")),
        ("small trees, balanced", BASE, MEAN),
    ],
    "facts": [
        ("small trees + towards home", BASE + ["towards_home"], MEAN),
        ("small trees + leaving the US", BASE + ["leaving_us"], MEAN),
        ("small trees + latitudes", BASE + LATS, MEAN),
        ("  home + latitudes", BASE + ["towards_home"] + LATS, MEAN),
        ("  home + budget", BASE + ["towards_home", "budget"], MEAN),
        ("  home + holiday", BASE + ["towards_home", "holiday"], MEAN),
        ("  home + region's usual fullness", BASE + ["towards_home", "region_usual"], MEAN),
        ("  home + region label", BASE + ["towards_home", "region_code"], MEAN),
    ],
}

if __name__ == "__main__":
    table = load_table()
    part = table[never_domestic(table)]
    print(f"{part['family'].nunique()} airline families, {len(part):,} rows")
    print(f"{'Google 83%':<44}{average_miss(part['load_factor'], GOOGLE_GUESS, part['SEATS']):6.2f}")
    print(f"{'Regional average':<44}{average_miss(part['load_factor'], regional_average(part), part['SEATS']):6.2f}")
    for name in sys.argv[1:] or PLANS:
        print(f"-- {name}")
        compare(table, PLANS[name])
