"""
Creates data/house_prices.csv: a synthetic house-price dataset with missing values.

Run from the project root:   uv run python data/make_house_data.py

You don't need to read this file to use the notebooks. It exists so the dataset
can be recreated, and it contains the "true" rules behind the prices.
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 1000

# ---------------------------------------------------------------- features
neighborhood = rng.choice(["Downtown", "Suburb", "Riverside", "Hillside", "Industrial"],
                          n, p=[0.20, 0.35, 0.15, 0.15, 0.15])
house_type = rng.choice(["Apartment", "Townhouse", "Detached"], n, p=[0.30, 0.25, 0.45])
is_apartment = house_type == "Apartment"
is_detached = house_type == "Detached"

area = np.where(is_apartment, rng.normal(900, 250, n),
                np.where(is_detached, rng.normal(2300, 600, n), rng.normal(1500, 350, n)))
area = area.clip(350, 6000).round()

bedrooms = np.clip(np.round(area / 600 + rng.normal(0, 0.7, n)), 1, 7)
bathrooms = np.clip(np.round(bedrooms * 0.6 + rng.normal(0.4, 0.5, n)), 1, 5)

# Old city centre, newer suburbs
age_scale = pd.Series(neighborhood).map(
    {"Downtown": 22, "Industrial": 20, "Riverside": 10, "Hillside": 7, "Suburb": 5}).values
age = np.clip(rng.gamma(2.0, age_scale), 0, 110).round()
year_built = (2026 - age).astype(int)

lot_size = np.where(is_apartment, 0, (area * rng.lognormal(0.9, 0.35, n)).round())
garage = np.where(is_apartment, rng.choice([0, 1], n, p=[0.7, 0.3]),
                  np.where(is_detached, rng.choice([0, 1, 2, 3], n, p=[0.15, 0.3, 0.45, 0.1]),
                           rng.choice([0, 1], n)))

dist_mean = pd.Series(neighborhood).map(
    {"Downtown": 3, "Suburb": 15, "Riverside": 8, "Hillside": 12, "Industrial": 10}).values
distance = (dist_mean + rng.normal(0, 3, n)).clip(0.5, 40).round(1)

school = np.clip(rng.normal(6.5, 1.5, n) + (neighborhood == "Hillside") * 1.0
                 - (neighborhood == "Industrial") * 1.2, 1, 10).round(1)

crime_mean = pd.Series(neighborhood).map(
    {"Downtown": 2.6, "Suburb": 1.4, "Riverside": 1.8, "Hillside": 1.3, "Industrial": 2.9}).values
crime = (crime_mean * rng.lognormal(0, 0.35, n)).round(2)

condition = rng.choice(["Poor", "Fair", "Good", "Excellent"], n, p=[0.10, 0.30, 0.45, 0.15])
has_pool = (rng.random(n) < np.where(is_detached, 0.2, 0.03)).astype(int)

# ---------------------------------------------------------------- the "true" price formula
neighborhood_bonus = pd.Series(neighborhood).map(
    {"Downtown": 120_000, "Riverside": 70_000, "Hillside": 40_000, "Suburb": 0, "Industrial": -60_000}).values
condition_bonus = pd.Series(condition).map(
    {"Poor": -40_000, "Fair": -15_000, "Good": 0, "Excellent": 35_000}).values

price = (40_000 + 120 * area + 10_000 * bathrooms + 5_000 * bedrooms + 15_000 * garage
         + 3 * lot_size - 1_500 * age + 15_000 * school - 2_500 * distance - 20_000 * crime
         + 25_000 * has_pool + neighborhood_bonus + condition_bonus
         + rng.normal(0, 25_000, n))
price = price.clip(50_000).round(-2)

houses = pd.DataFrame({
    "house_id": [f"H{10000 + i}" for i in range(n)],
    "neighborhood": neighborhood, "house_type": house_type,
    "area_sqft": area, "bedrooms": bedrooms, "bathrooms": bathrooms,
    "year_built": year_built, "lot_size_sqft": lot_size, "garage_spaces": garage,
    "distance_to_city_km": distance, "school_rating": school, "crime_rate": crime,
    "condition": condition, "has_pool": has_pool,
    "transfer_tax_paid": (price * 0.02).round(),  # leaky on purpose: paid only AFTER the sale
    "price": price,
})

# ---------------------------------------------------------------- make it messy
messy = houses.copy()
# Random blanks (MCAR)
messy.loc[rng.random(n) < 0.12, "school_rating"] = np.nan
messy.loc[rng.random(n) < 0.04, "bathrooms"] = np.nan
messy.loc[rng.random(n) < 0.06, "condition"] = np.nan
# Old records lost in old neighborhoods (MAR: depends on neighborhood)
old_area = messy["neighborhood"].isin(["Downtown", "Industrial"])
messy.loc[rng.random(n) < np.where(old_area, 0.30, 0.03), "year_built"] = np.nan
# High-crime areas don't report (MNAR: depends on the hidden value itself)
high_crime = messy["crime_rate"] > messy["crime_rate"].quantile(0.70)
messy.loc[rng.random(n) < np.where(high_crime, 0.40, 0.04), "crime_rate"] = np.nan
# "Missing means none": apartments have no lot, blank garage = no garage
messy.loc[is_apartment, "lot_size_sqft"] = np.nan
messy.loc[(messy["garage_spaces"] == 0) & (rng.random(n) < 0.8), "garage_spaces"] = np.nan
messy.loc[rng.random(n) < 0.03, "lot_size_sqft"] = np.nan

out = Path(__file__).parent / "house_prices.csv"
messy.to_csv(out, index=False)
print(f"Saved {out}  ({len(messy)} rows, {messy.isna().sum().sum()} missing cells)")
