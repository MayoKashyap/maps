"""How steady is the final-test win? Re-pick the 30 airlines at random 2,000 times.
Describes the result already in final_test_result.txt; changes nothing."""
import joblib
import numpy as np

from final_test import load_test, model_inputs, GOOGLE_GUESS, IATA_FILE
from train import gain_range
import pandas as pd

saved = joblib.load("model.joblib")
df = load_test(rehearse=False)
ours = saved["models"]["guess"].predict(model_inputs(df, saved))
iata = pd.read_csv(IATA_FILE).query("market == 'international'")
lookup = iata.set_index(["region", "period"])["load_factor_pct"] / 100
region = np.array([lookup[r, min(y, 2025)] for r, y in zip(df["home_region"], df["year"])])
part = df.rename(columns={"seats": "SEATS", "airline": "family"})
for name, theirs in [("83%", GOOGLE_GUESS), ("regional average", region)]:
    low, high = gain_range(part, ours, theirs)
    print(f"Gain over {name}: 95% range {low:+.2f} to {high:+.2f} points")
