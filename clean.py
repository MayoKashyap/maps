"""Step 1 (and the cleaning rules from step 2): load the flight data and tidy it.

Run it:  .venv/bin/python clean.py
"""
import pandas as pd

RAW_FILE = "data/T_T100_SEGMENT_ALL_CARRIER.csv"

COLUMNS = [
    "DEPARTURES_PERFORMED", "SEATS", "PASSENGERS", "DISTANCE",
    "UNIQUE_CARRIER", "UNIQUE_CARRIER_NAME", "REGION",
    "ORIGIN", "ORIGIN_COUNTRY_NAME", "DEST", "DEST_COUNTRY_NAME",
    "AIRCRAFT_CONFIG", "YEAR", "MONTH", "CLASS",
]


def load_raw(path=RAW_FILE):
    # keep_default_na=False: otherwise pandas reads the airline code "NA" as "missing".
    return pd.read_csv(path, usecols=COLUMNS, keep_default_na=False, na_values=[""])


def load_factor(df):
    """Total passengers / total seats. Never an average of percentages."""
    return df["PASSENGERS"].sum() / df["SEATS"].sum()


def keep_scheduled(raw):
    """CLASS F means scheduled passenger flights."""
    return raw[raw["CLASS"] == "F"]


def clean(raw):
    """The cleaning rules, in the order PRD.md lists them."""
    df = keep_scheduled(raw)

    # 1. Passenger planes only, and no impossible rows.
    df = df[df["AIRCRAFT_CONFIG"] == 1]
    df = df[(df["SEATS"] > 0) & (df["DEPARTURES_PERFORMED"] > 0)]
    df = df[df["PASSENGERS"] <= df["SEATS"]]

    # 2. One row per airline, route and month.
    keys = ["UNIQUE_CARRIER", "ORIGIN", "DEST", "YEAR", "MONTH"]
    table = df.groupby(keys, as_index=False).agg(
        name=("UNIQUE_CARRIER_NAME", "first"),
        origin_country=("ORIGIN_COUNTRY_NAME", "first"),
        dest_country=("DEST_COUNTRY_NAME", "first"),
        distance=("DISTANCE", "first"),
        flights=("DEPARTURES_PERFORMED", "sum"),
        SEATS=("SEATS", "sum"),
        PASSENGERS=("PASSENGERS", "sum"),
    )
    table["plane_size"] = table["SEATS"] / table["flights"]

    # 3. Drop routes with hardly any flights, and tiny planes.
    table = table[(table["flights"] >= 4) & (table["plane_size"] >= 30)]

    # 4. Drop airlines with fewer than 20,000 seats in total.
    airline_seats = table.groupby("UNIQUE_CARRIER")["SEATS"].transform("sum")
    table = table[airline_seats >= 20_000].reset_index(drop=True)

    table["load_factor"] = table["PASSENGERS"] / table["SEATS"]
    us = "United States"
    table["domestic"] = ((table["origin_country"] == us) & (table["dest_country"] == us)).astype(int)
    return table


def never_domestic(table):
    """True for rows of airlines that never fly within the US."""
    return table.groupby("UNIQUE_CARRIER")["domestic"].transform("max") == 0


if __name__ == "__main__":
    raw = load_raw()
    print(f"Raw file: {len(raw):,} rows, {raw['UNIQUE_CARRIER'].nunique()} airlines")
    scheduled = keep_scheduled(raw)
    print(f"Scheduled passenger rows (CLASS F): {len(scheduled):,}")
    for code in ["QR", "EK"]:
        print(f"{code}: {load_factor(scheduled[scheduled['UNIQUE_CARRIER'] == code]):.1%} full")
    print(f"All airlines: {load_factor(scheduled):.1%} full")
    with_seats = scheduled[scheduled["SEATS"] > 0]
    wrong = (with_seats["PASSENGERS"] / with_seats["SEATS"]).mean()
    print(f"The WRONG way (averaging percentages): {wrong:.1%}")
