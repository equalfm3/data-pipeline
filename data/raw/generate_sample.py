#!/usr/bin/env python3
"""Generate sample data for the pipeline demo."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)
n = 5000

# Generate e-commerce transaction data
dates = [datetime(2024, 1, 1) + timedelta(hours=np.random.randint(0, 8760)) for _ in range(n)]
user_ids = [f"user_{np.random.randint(1, 200)}" for _ in range(n)]
categories = np.random.choice(["electronics", "clothing", "food", "books", "sports"], n)
amounts = np.abs(np.random.lognormal(3.5, 1.2, n)).round(2)
quantities = np.random.randint(1, 10, n)

df = pd.DataFrame({
    "transaction_id": [f"txn_{i:05d}" for i in range(n)],
    "user_id": user_ids,
    "timestamp": dates,
    "category": categories,
    "amount": amounts,
    "quantity": quantities,
    "is_fraud": np.random.choice([0, 1], n, p=[0.97, 0.03]),
})

df = df.sort_values("timestamp").reset_index(drop=True)
df.to_csv("transactions.csv", index=False)
print(f"Generated transactions.csv: {len(df)} rows")

# Generate user features
users = sorted(set(user_ids))
user_df = pd.DataFrame({
    "user_id": users,
    "account_age_days": np.random.randint(1, 1000, len(users)),
    "total_purchases": np.random.randint(1, 200, len(users)),
    "avg_order_value": np.random.lognormal(3.5, 0.8, len(users)).round(2),
    "region": np.random.choice(["US", "EU", "APAC", "LATAM"], len(users)),
})
user_df.to_csv("users.csv", index=False)
print(f"Generated users.csv: {len(user_df)} rows")
