"""
Creates data/churn.csv: a made-up dataset of 2,000 customers of an internet provider.

Run from the project root:   uv run python data/make_churn_data.py

You don't need to read this file to do the assignment.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
n = 2000

contract = rng.choice(["Monthly", "One year", "Two year"], n, p=[0.55, 0.25, 0.20])
internet = rng.choice(["DSL", "Cable", "Fiber"], n, p=[0.30, 0.35, 0.35])
months = np.where(contract == "Monthly", rng.gamma(1.5, 10, n), rng.gamma(4.0, 9, n))
months = months.clip(1, 72).round().astype(int)
fee = (pd.Series(internet).map({"DSL": 35, "Cable": 50, "Fiber": 70}).values
       + rng.normal(0, 8, n)).round(2)
calls = rng.poisson(1.3, n)
late = rng.poisson(0.6, n)

# the "true" rule: who is likely to leave
score = (-2.6
         + pd.Series(contract).map({"Monthly": 1.2, "One year": -0.5, "Two year": -1.4}).values
         - 0.045 * months
         + 0.035 * (fee - 52)
         + 0.55 * calls
         + 0.40 * late
         + 0.9 * ((calls >= 3) & (contract == "Monthly")))
churned = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

# leaky on purpose: filled in only after a customer has already cancelled
closing_fee = np.where(churned == 1, rng.choice([0, 25, 50], n, p=[0.05, 0.45, 0.50]), 0)

data = pd.DataFrame({
    "customer_id": [f"C{5000 + i}" for i in range(n)],
    "contract": contract,
    "internet": internet,
    "months_with_us": months,
    "monthly_fee": fee,
    "support_calls": calls.astype(float),
    "late_payments": late,
    "closing_fee": closing_fee,
    "churned": churned,
})
data.loc[rng.random(n) < 0.04, "monthly_fee"] = np.nan
data.loc[rng.random(n) < 0.06, "support_calls"] = np.nan

out = Path(__file__).parent / "churn.csv"
data.to_csv(out, index=False)
print(f"Saved {out}  ({len(data)} rows, churn rate {data['churned'].mean():.2f})")
