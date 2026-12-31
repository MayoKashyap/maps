"""Checkpoint 5: does the API do what it should?

Run it:  .venv/bin/python test_api.py     (the 5-flight check needs the data files)
"""
import time

from fastapi.testclient import TestClient

from api import COUNTRIES, SAVED, app, pollution_change
from experiments import home_country, load_table

client = TestClient(app)


def ask(**changes):
    flight = dict(origin="JFK", destination="LHR", month=7, seats=290, airline_country="GB")
    return client.get("/predict", params={**flight, **changes})


print("Docs page opens:", client.get("/docs").status_code == 200)

for fullness, expected in [(0.60, 38), (0.83, 0), (0.91, -9)]:
    change = round(pollution_change(fullness))
    print(f"{fullness:.0%} full gives {change:+d}%  (should be {expected:+d}%)")
    assert change == expected

table = load_table()
table["home"] = home_country(table)
code_of = {name: code for code, (name, _) in COUNTRIES.items()}
flights = table[(table["domestic"] == 0) & (table["plane_size"] % 1 == 0) & table["home"].isin(code_of)].sample(4, random_state=1)
flights = [*flights.itertuples(), next(table[(table["domestic"] == 1) & (table["plane_size"] % 1 == 0)].sample(1, random_state=1).itertuples())]
for f in flights:
    direct = SAVED["models"]["guess"].predict([[getattr(f, name) for name in SAVED["features"]]])[0]
    reply = ask(origin=f.ORIGIN, destination=f.DEST, month=f.MONTH, seats=int(f.plane_size), airline_country=code_of[f.home])
    api = reply.json()["guess_percent"]
    print(f"{f.UNIQUE_CARRIER} {f.ORIGIN}-{f.DEST}: model {100 * direct:.1f}%, API {api}%, "
          f"distance {f.distance:.0f} vs {reply.json()['distance_miles']} miles")
    assert abs(100 * direct - api) < 0.06

san_juan = ask(origin="JFK", destination="SJU", airline_country="US").json()
print("Puerto Rico counts as the US:", san_juan["domestic"] and san_juan["touches_us"])
assert san_juan["domestic"] and san_juan["touches_us"]
assert ask(airline_country="gb ").status_code == 200

for name, bad in [("old and new code", dict(origin="PBI", destination="DJT")), ("month 13", dict(month=13)), ("made-up airport", dict(origin="QQQ")), ("0 seats", dict(seats=0)),
                  ("same airport", dict(destination="JFK")), ("unknown country", dict(airline_country="ZZ"))]:
    reply = ask(**bad)
    print(f"{name}: {reply.status_code} {reply.json()['detail']}")
    assert reply.status_code in (404, 422) and "guess_percent" not in reply.json()

start = time.perf_counter()
print(ask().json())
print(f"Answered in {time.perf_counter() - start:.3f} seconds")
