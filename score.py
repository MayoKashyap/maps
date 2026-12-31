"""Step 2: score a guess, and see how Google's 83% does.

Run it:  .venv/bin/python score.py
"""
import numpy as np

from clean import clean, load_raw, never_domestic

GOOGLE_GUESS = 0.83


def average_miss(truth, guess, seats):
    """Seat-weighted mean absolute error, in percentage points."""
    truth, seats = np.asarray(truth, float), np.asarray(seats, float)
    gap = np.abs(truth - np.asarray(guess, float))
    return 100 * (seats * gap).sum() / seats.sum()


if __name__ == "__main__":
    print(f"By-hand example: {average_miss([0.73, 0.87], 0.83, [100, 300]):.1f} points")
    table = clean(load_raw())
    print(f"Cleaned table: {len(table):,} rows, {table['UNIQUE_CARRIER'].nunique()} airlines")
    foreign = table[never_domestic(table)]
    print(f"Never fly within the US: {foreign['UNIQUE_CARRIER'].nunique()} airlines, {len(foreign):,} rows")
    for label, part in [("those airlines", foreign), ("all airlines", table)]:
        miss = average_miss(part["load_factor"], GOOGLE_GUESS, part["SEATS"])
        print(f"Google's 83% on {label}: {miss:.1f} points")
