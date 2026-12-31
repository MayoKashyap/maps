# Flight fullness predictor

When Google has no data on how full a flight is, its emissions model assumes **83%**.
This project tries to guess better for airlines the model has never seen.

| Average miss, in points | Google's 83% | Regional average | This model |
| --- | --- | --- | --- |
| 100 airlines on US routes, each hidden while tested | 9.19 | 9.20 | **8.27** |
| 30 airlines on Australian routes, scored once | 11.92 | 12.13 | **11.37** |

The first gain is about 10%, and it stays positive when the airlines are randomly re-picked. Whether it reaches
the 10% goal is not proven: it was 10.0% over the 3 shuffles used here, 9.7% (a miss of 8.30) over 10. **The second could be luck:**
its 95% range runs from 0.46 points worse than 83% to 1.71 points better.

## What doesn't work

- **The evidence is weakest where it matters most.** Google already uses the same US data, plus a paid source
  (ch-aviation) for other airlines. Its 83% applies to whatever is left, which may differ from both tests. The only
  test outside the US covers Australian routes, with 28 of the 30
  airlines from Asia Pacific.
- **The range is too narrow outside the US.** It should hold the truth 80% of the time. It did on US
  routes (79.8%), but only 70.7% on Australian ones.
- **It lost where distances were known well.** On those 8 airlines it missed by 22.5 points against 21.7
  for 83%. Most of the other distances in that test are approximate.
- **It misses very empty airlines.** Nauru Airlines was 44% full; the model said 83%.
- The 8.27 comes after trying about 25 setups on the same airlines, so it is probably slightly flattering.
- Some of the US gain comes from sister airlines and shared routes. Also hiding whole ownership groups (such as
  Lufthansa and Swiss) gave 8.39; also hiding the tested routes gave 8.34. Both still beat 9.19.
- It predicts a typical flight in a month, not one flight on one day, and ignores cargo's share of pollution.

## How it works

Gradient boosted trees (scikit-learn) use six facts: distance, plane size, month, domestic or not, whether the
plane is flying towards the airline's home country, and how full airlines from that region usually are.
Whole airline families are hidden during testing, so the model can't recognise an airline.

## Run the website

Needs Python 3.13. The trained model is included.

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn api:app --port 8000
```

Open http://localhost:8000. The API's own test page is at http://localhost:8000/docs.

## Get the same numbers

The data is not in this repo. Download it first (about 600 MB):

```
mkdir -p data/reference
curl -L -o data/T_T100_SEGMENT_ALL_CARRIER.csv https://raw.githubusercontent.com/admacpherson/T-100-Aviation-Data/9f0196b2a1058569ae9c0c594921ba9368ef8b55/data/T_T100_SEGMENT_ALL_CARRIER.csv
.venv/bin/python download_t100.py data/t100_more 2023 2024 2025
curl -L -o data/reference/ourairports.csv https://davidmegginson.github.io/ourairports-data/airports.csv
curl -L -o data/reference/countries.csv https://davidmegginson.github.io/ourairports-data/countries.csv
cp reference/iata_regional_load_factors.csv data/reference/
```

| Run | What it shows |
| --- | --- |
| `clean.py`, `score.py`, `step3.py` | Steps 1 to 3, on the original January to July 2024 file |
| `prepare.py`, then `train.py` | The US result above; saves `model.joblib` |
| `experiments.py` | Every setup tried ([results](EXPERIMENTS.md)) |
| `test_api.py` | The API checks |

The government revises its data, so a fresh download can shift the numbers slightly.
The final test has [rules fixed beforehand](FINAL_TEST_RULES.md) and a [saved result](final_test_result.txt).
Its full input table is not in this repo, but [this list](reference/final_test_airlines.csv) gives each
airline's result and links to the Australian government files behind it.

## Sources

US DOT T-100 Segment data, Australia's BITRE, IATA full-year releases, OurAirports, and
[Google's Travel Impact Model](https://github.com/google/travel-impact-model) (83% confirmed December 31, 2026).
