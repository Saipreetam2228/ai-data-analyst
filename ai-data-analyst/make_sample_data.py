"""Creates sample_data.csv: a small, deliberately messy sales dataset for testing."""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 600
regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Clothing", "Grocery", "Furniture"]
dates = pd.date_range("2025-01-01", periods=365, freq="D")

df = pd.DataFrame({
    "order_id": np.arange(1000, 1000 + n),
    "order_date": rng.choice(dates, n).astype("datetime64[D]").astype(str),
    "region": rng.choice(regions, n, p=[0.3, 0.25, 0.25, 0.2]),
    "category": rng.choice(categories, n),
    "quantity": rng.integers(1, 10, n).astype(float),
    "unit_price": rng.normal(60, 20, n).round(2),
})
df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)
df["customer_rating"] = rng.integers(1, 6, n).astype(float)

# make it messy
df.loc[rng.choice(n, 40, replace=False), "customer_rating"] = np.nan
df.loc[rng.choice(n, 25, replace=False), "region"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "unit_price"] = rng.uniform(400, 900, 10).round(2)  # outliers
df["region"] = df["region"].apply(lambda v: f"  {v} " if isinstance(v, str) and rng.random() < 0.1 else v)
df["revenue"] = df["revenue"].apply(lambda v: f"${v:,.2f}")  # number stored as text
df = pd.concat([df, df.sample(15, random_state=1)], ignore_index=True)  # duplicates
df.to_csv("sample_data.csv", index=False)
print("sample_data.csv written:", df.shape)
