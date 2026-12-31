"""Download the US government's T-100 Segment (All Carriers) table, one CSV per year.

Usage:  python3 download_t100.py OUTPUT_FOLDER 2023 2024 2025 2026

The government site (BTS TranStats) has no direct link to the data, only a web
form: you tick columns, pick a year and press "Download". This script does the
same thing in two steps:

  1. GET the form page. It contains hidden values the site expects to get back.
  2. POST the form with those hidden values, our ticked columns and the year.
     The site replies with a zip file that has one CSV inside.

Only Python's built-in tools are used, so there is nothing to install.
"""

import io
import re
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from http.cookiejar import CookieJar
from pathlib import Path

# The odd-looking codes at the end are how the site names this table (FMG).
FORM_URL = (
    "https://www.transtats.bts.gov/DL_SelectFields.aspx"
    "?gnoyr_VQ=FMG&QO_fu146_anzr=Nv4%20Pn44vr45"
)

# The columns to tick: the same ones as in data/T_T100_SEGMENT_ALL_CARRIER.csv.
COLUMNS = """
DEPARTURES_SCHEDULED DEPARTURES_PERFORMED PAYLOAD SEATS PASSENGERS FREIGHT MAIL
DISTANCE RAMP_TO_RAMP AIR_TIME UNIQUE_CARRIER UNIQUE_CARRIER_NAME REGION CARRIER
CARRIER_NAME CARRIER_GROUP_NEW ORIGIN_CITY_MARKET_ID ORIGIN ORIGIN_CITY_NAME
ORIGIN_STATE_NM ORIGIN_COUNTRY_NAME ORIGIN_WAC DEST_CITY_MARKET_ID DEST
DEST_CITY_NAME DEST_STATE_NM DEST_COUNTRY_NAME DEST_WAC AIRCRAFT_GROUP
AIRCRAFT_TYPE AIRCRAFT_CONFIG YEAR QUARTER MONTH DISTANCE_GROUP CLASS DATA_SOURCE
""".split()


def hidden_value(page, name):
    """Find one of the form's hidden values in the page's HTML."""
    match = re.search(rf'id="{name}" value="([^"]*)"', page)
    if match is None:
        raise RuntimeError(f"{name} is not on the page. Has the site changed?")
    return match.group(1)


def download_year(year):
    """Return the zip file for one year, as bytes."""
    # The cookie jar makes the site see both requests as the same visitor.
    browser = urllib.request.build_opener(
        urllib.request.HTTPCookieProcessor(CookieJar())
    )

    # Step 1: get the form.
    with browser.open(FORM_URL, timeout=120) as reply:
        page = reply.read().decode("utf-8", errors="replace")

    # Step 2: fill it in and send it back.
    form = {
        "__EVENTTARGET": "",
        "__EVENTARGUMENT": "",
        "__LASTFOCUS": "",
        "__VIEWSTATE": hidden_value(page, "__VIEWSTATE"),
        "__VIEWSTATEGENERATOR": hidden_value(page, "__VIEWSTATEGENERATOR"),
        "__EVENTVALIDATION": hidden_value(page, "__EVENTVALIDATION"),
        "txtSearch": "",
        "cboGeography": "All",
        "cboYear": str(year),
        "cboPeriod": "All",  # every month of the year
        "btnDownload": "Download",
    }
    for column in COLUMNS:
        form[column] = "on"  # "on" means the box is ticked

    body = urllib.parse.urlencode(form).encode()
    with browser.open(FORM_URL, data=body, timeout=600) as reply:
        content = reply.read()

    # Every zip file starts with "PK". Anything else is probably an error page.
    if not content.startswith(b"PK"):
        raise RuntimeError(f"Expected a zip file but got: {content[:200]!r}")
    return content


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: python3 download_t100.py OUTPUT_FOLDER YEAR [YEAR ...]")

    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)

    for year in sys.argv[2:]:
        target = folder / f"t100_segment_{year}.csv"
        if target.exists():
            print(f"{target} already exists, skipping it")
            continue

        for attempt in range(1, 4):  # try up to 3 times
            try:
                content = download_year(year)
                break
            except (OSError, RuntimeError) as error:
                print(f"{year}, try {attempt}: {error}")
                if attempt == 3:
                    raise
                time.sleep(20)

        # Take the one CSV out of the zip and save it, unchanged.
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            names = [n for n in archive.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise RuntimeError(f"Expected one CSV in the zip, found {names}")
            target.write_bytes(archive.read(names[0]))
        print(f"{target}: {target.stat().st_size / 1e6:.1f} MB")
        time.sleep(5)  # be polite to the server


if __name__ == "__main__":
    main()
