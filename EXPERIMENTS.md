# Step 4 experiments

Average miss in points on 100 airlines (87 families) that never fly within the US, 2023 to 2025.
Each score is the mean of 3 shuffles. Lower is better. Luck alone moves a score by about 0.1.

| Setup | Miss |
| --- | --- |
| Google's 83% | 9.19 |
| IATA regional average | 9.20 |
| Basic facts, default trees | 8.79 |
| Basic facts, small trees aiming at the median, airlines balanced | 8.72 |
| ... + budget airline | 8.69 |
| ... + holiday route | 8.74 |
| ... + region's usual fullness | 8.66 |
| ... + region as a label | 8.67 |
| ... + leaving the US or not | 8.47 |
| ... + flying towards the airline's home (works anywhere) | 8.55 |
| ... + towards home + region's usual | 8.48 |
| ... + towards home + region's usual + budget | 8.47 |
| Towards home + region's usual, 16 leaves | 8.30 |
| **Towards home + region's usual, 32 leaves (chosen)** | **8.27** |
| Same, 64 leaves | 8.29 |
| Chosen + budget | 8.29 |
| Chosen + holiday | 8.24 |
| Chosen without region | 8.42 |

**Dropped:** budget and holiday (gains within luck), airport latitude (small-tree test on the mean:
8.86 against 8.91 without it, and 8.83 against 8.74 once "towards home" was in), and "leaving the US",
which means nothing for flights elsewhere.

Over 10 shuffles instead of 3, the chosen setup scores 8.30 (9.7% better than Google), so treat
the 10% goal as "about met", not proven.

About 25 setups were tried on the same airlines, so 8.27 is probably slightly flattering.
Re-run with `.venv/bin/python experiments.py` (add a group name to run only part of it).
