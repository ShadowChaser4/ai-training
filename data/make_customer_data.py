"""
Creates data/customers.csv: a made-up dataset of 600 online shop customers.

Run from the project root:   uv run python data/make_customer_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)

columns = ["visits_per_month", "minutes_per_visit", "orders_per_month", "avg_order_value",
           "discount_share", "returns_share", "days_since_last_order", "app_share"]

# one row per hidden group: the average behaviour, in the same order as `columns`
groups = [
    # size, averages
    (180, [14, 12, 5.0, 35, 0.20, 0.05,  8, 0.80]),   # frequent buyers
    (150, [ 3,  9, 0.8, 140, 0.10, 0.08, 30, 0.35]),  # big spenders
    (170, [ 9, 22, 2.0, 30, 0.75, 0.12, 18, 0.55]),   # discount hunters
    (100, [ 1.5, 4, 0.3, 40, 0.30, 0.10, 95, 0.25]),  # drifting away
]
spread = np.array([2.5, 3.0, 0.6, 12, 0.10, 0.04, 9, 0.14])

data = pd.DataFrame(
    np.vstack([rng.normal(mean, spread, (size, len(columns))) for size, mean in groups]),
    columns=columns,
)
data = data.clip(lower=0)
for share in ["discount_share", "returns_share", "app_share"]:
    data[share] = data[share].clip(upper=1)
data = data.round(2).sample(frac=1, random_state=7).reset_index(drop=True)
data.insert(0, "customer_id", [f"C{1000 + i}" for i in range(len(data))])

out = Path(__file__).parent / "customers.csv"
data.to_csv(out, index=False)
print(f"Saved {out}  ({len(data)} rows)")
