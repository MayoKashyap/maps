"""Make the small places.json the website needs: airports, countries and airline regions.

Run it:  .venv/bin/python make_places.py
Source: OurAirports (public domain), downloaded to data/reference/.
"""
import json

import pandas as pd

MIDDLE_EAST = set("AE BH IL IQ IR JO KW LB OM PS QA SA SY YE".split())
NORTH_AMERICA = set("US CA BM GL PM".split())
# Counted as Europe although they are partly or fully in Asia on the map.
EUROPE_EXTRA = set("TR CY GE AM AZ KZ KG TJ TM UZ RU".split())
# The flight data counts these as the United States: Puerto Rico, US Virgin Islands,
# Guam, Northern Marianas, American Samoa.
US_TERRITORIES = set("PR VI GU MP AS".split())
CONTINENTS = {"AF": "Africa", "AS": "Asia Pacific", "OC": "Asia Pacific", "EU": "Europe",
              "NA": "Latin America", "SA": "Latin America"}


def region(code, continent):
    if code in MIDDLE_EAST:
        return "Middle East"
    if code in NORTH_AMERICA:
        return "North America"
    return "Europe" if code in EUROPE_EXTRA else CONTINENTS.get(continent)


airports = pd.read_csv("data/reference/ourairports.csv", keep_default_na=False)
airports = airports[(airports["iata_code"].str.len() == 3) & (airports["scheduled_service"] == "yes")
                    & (airports["type"] != "closed")].drop_duplicates("iata_code")
# West Palm Beach changed its code from PBI to DJT. Accept both.
old_code = airports[airports["ident"] == "KPBI"].assign(iata_code="PBI")
airports = pd.concat([airports, old_code]).drop_duplicates("iata_code")
airports["iso_country"] = airports["iso_country"].mask(airports["iso_country"].isin(US_TERRITORIES), "US")
countries = pd.read_csv("data/reference/countries.csv", keep_default_na=False)
out = {
    "airports": {a.iata_code: [a.name, a.municipality, a.iso_country,
                               round(float(a.latitude_deg), 4), round(float(a.longitude_deg), 4)]
                 for a in airports.itertuples(index=False)},
    "countries": {c.code: [c.name, region(c.code, c.continent)]
                  for c in countries.itertuples(index=False) if region(c.code, c.continent) and c.code not in US_TERRITORIES | {"ZZ"}},  # ZZ = "unknown"
}
json.dump(out, open("places.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(out["airports"]), "airports,", len(out["countries"]), "countries")
