"""Step 5: the API. It only reads the saved model; it never trains.

Run it:  .venv/bin/uvicorn api:app --port 8000     then open http://localhost:8000
"""
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

HERE = Path(__file__).parent
GOOGLE_GUESS = 0.83
SAVED = joblib.load(HERE / "model.joblib")
PLACES = json.loads((HERE / "places.json").read_text(encoding="utf-8"))
AIRPORTS, COUNTRIES = PLACES["airports"], PLACES["countries"]

app = FastAPI(title="Flight fullness predictor")


def miles_between(a, b):
    """Shortest distance over the globe between two airports (haversine formula)."""
    lat1, lon1, lat2, lon2 = map(radians, (a[3], a[4], b[3], b[4]))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 3958.8 * asin(sqrt(h))


def pollution_change(fullness):
    """Percent change in pollution per passenger compared with Google's 83%."""
    return 100 * (GOOGLE_GUESS / fullness - 1)


def predict_fullness(distance, plane_size, month, domestic, towards_home, region):
    """The guess and its range, as fractions."""
    facts = {"distance": distance, "plane_size": plane_size, "MONTH": month, "domestic": domestic,
             "towards_home": towards_home, "region_usual": SAVED["region_usual"][region]}
    row = [[float(facts[name]) for name in SAVED["features"]]]
    guess, low, high = (float(SAVED["models"][k].predict(row)[0]) for k in ("guess", "low", "high"))
    low, high = low - SAVED["extra"], high + SAVED["extra"]
    guess = min(max(guess, 0.01), 1.0)
    return guess, max(min(low, guess), 0.01), min(max(high, guess), 1.0)


def find_airport(code):
    code = code.strip().upper()
    if code not in AIRPORTS:
        raise HTTPException(404, f"We don't know an airport with the code “{code}”. "
                                 "Use the 3-letter code on your ticket, like JFK or LHR.")
    return code, AIRPORTS[code]


@app.get("/predict")
def predict(
    origin: str = Query(max_length=40, description="Airport you leave from, e.g. JFK"),
    destination: str = Query(max_length=40, description="Airport you land at, e.g. LHR"),
    month: int = Query(description="1 to 12"),
    seats: int = Query(description="Seats on the plane"),
    airline_country: str = Query(max_length=40, description="2-letter code of the airline's home country, e.g. GB"),
):
    if not 1 <= month <= 12:
        raise HTTPException(422, "The month must be between 1 and 12.")
    if not 30 <= seats <= 700:
        raise HTTPException(422, "The plane must have between 30 and 700 seats.")
    origin, start = find_airport(origin)
    destination, end = find_airport(destination)
    if origin == destination:
        raise HTTPException(422, "Pick two different airports.")
    home = airline_country.strip().upper()
    if home not in COUNTRIES:
        raise HTTPException(422, "Pick the airline's home country from the list.")

    distance = miles_between(start, end)
    if distance < 1:  # one airport can have an old and a new code
        raise HTTPException(422, "Those two codes are the same airport. Pick two different airports.")
    domestic = int(start[2] == end[2])
    towards_home = int(end[2] == home) - int(start[2] == home)
    guess, low, high = predict_fullness(distance, seats, month, domestic, towards_home, COUNTRIES[home][1])
    return {
        "route": f"{start[1] or start[0]} ({origin}) to {end[1] or end[0]} ({destination})",
        "distance_miles": round(distance),
        "domestic": bool(domestic),
        "google_percent": 83,
        "guess_percent": round(100 * guess, 1),
        "low_percent": round(100 * low, 1),
        "high_percent": round(100 * high, 1),
        "pollution_change_percent": round(pollution_change(guess), 1),
        "touches_us": "US" in (start[2], end[2]),
    }


@app.get("/places", include_in_schema=False)
def places():
    return FileResponse(HERE / "places.json", media_type="application/json")


@app.get("/", include_in_schema=False)
def page():
    return FileResponse(HERE / "index.html")
