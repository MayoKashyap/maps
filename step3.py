"""Step 3: the first models, tested on hidden airlines.

Run it:  .venv/bin/python step3.py
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, KFold

from clean import clean, load_raw, never_domestic
from score import GOOGLE_GUESS, average_miss

FEATURES = ["distance", "plane_size", "MONTH", "domestic"]


def hidden_guesses(model, table, splitter, check_airlines=True):
    """Guess every row using a model that did not train on that row's part."""
    guesses = np.zeros(len(table))
    airlines = table["name"].to_numpy()  # name, not code: Tradewind has two codes
    overlap = 0
    for train, test in splitter.split(table, groups=airlines):
        overlap += len(set(airlines[train]) & set(airlines[test]))
        model.fit(table[FEATURES].iloc[train], table["load_factor"].iloc[train],
                  sample_weight=table["SEATS"].iloc[train])
        guesses[test] = model.predict(table[FEATURES].iloc[test])
    if check_airlines:
        print(f"  airlines in both training and test: {overlap}")
        assert overlap == 0
    return guesses


if __name__ == "__main__":
    table = clean(load_raw())
    test_rows = never_domestic(table).to_numpy()
    part = table[test_rows]

    def score(guess):
        return average_miss(part["load_factor"], guess[test_rows], part["SEATS"])

    google = np.full(len(table), GOOGLE_GUESS)
    print(f"Google's 83%: {score(google):.2f}")
    print("Straight line")
    print(f"  miss: {score(hidden_guesses(LinearRegression(), table, GroupKFold(10))):.2f}")
    print("Tree model")
    trees = hidden_guesses(HistGradientBoostingRegressor(random_state=0), table, GroupKFold(10))
    print(f"  miss: {score(trees):.2f}")

    wins = 0
    for _, rows in part.groupby("UNIQUE_CARRIER"):
        i = rows.index
        ours = average_miss(rows["load_factor"], trees[i], rows["SEATS"])
        wins += ours < average_miss(rows["load_factor"], GOOGLE_GUESS, rows["SEATS"])
    print(f"  beats 83% on {wins} of {part['UNIQUE_CARRIER'].nunique()} airlines")

    print("CHEATING on purpose (rows split at random)")
    cheat = hidden_guesses(HistGradientBoostingRegressor(random_state=0), table,
                           KFold(10, shuffle=True, random_state=0), check_airlines=False)
    print(f"  miss: {score(cheat):.2f}  <- fake: it has already seen these airlines")
