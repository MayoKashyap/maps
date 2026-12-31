"""Step 4: clean the 36 months of 2023-2025 once and save a small table.

Run it:  .venv/bin/python prepare.py
"""
import pandas as pd

from clean import clean, load_factor, load_raw

YEARS = [2023, 2024, 2025]
CLEAN_FILE = "data/clean_2023_2025.pkl"

if __name__ == "__main__":
    raw = pd.concat([load_raw(f"data/t100_more/t100_segment_{y}.csv") for y in YEARS],
                    ignore_index=True)
    table = clean(raw)
    table.to_pickle(CLEAN_FILE)
    months = table.groupby("MONTH")["YEAR"].nunique()
    print(f"Raw rows: {len(raw):,}")
    print(f"Clean table: {len(table):,} rows, {table['UNIQUE_CARRIER'].nunique()} airlines, "
          f"{table.groupby(['YEAR', 'MONTH']).ngroups} months, {load_factor(table):.1%} full")
    print(f"Every calendar month appears at least {months.min()} times (months seen: {len(months)})")
