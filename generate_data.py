import pandas as pd
import numpy as np

np.random.seed(42)

N = 10000

data = pd.DataFrame({
    "transaction_id": range(1, N + 1),
    "amount": np.random.randint(100, 20000, N),
    "account_age_days": np.random.randint(1, 1000, N),
    "previous_orders": np.random.randint(0, 100, N),
    "previous_refunds": np.random.randint(0, 10, N),
    "previous_chargebacks": np.random.randint(0, 3, N),
    "transactions_last_1h": np.random.randint(1, 10, N),
    "transactions_last_24h": np.random.randint(1, 30, N),
    "device_change": np.random.randint(0, 2, N),
    "billing_shipping_mismatch": np.random.randint(0, 2, N),
})

risk_score = (
    (data["amount"] > 12000).astype(int) +
    (data["account_age_days"] < 30).astype(int) +
    (data["transactions_last_1h"] > 5).astype(int) +
    (data["device_change"] == 1).astype(int) +
    (data["billing_shipping_mismatch"] == 1).astype(int) +
    (data["previous_chargebacks"] > 0).astype(int)
)

probability = (
    0.01
    + 0.10 * (data["amount"] > 12000)
    + 0.12 * (data["account_age_days"] < 30)
    + 0.12 * (data["transactions_last_1h"] > 5)
    + 0.10 * (data["device_change"] == 1)
    + 0.10 * (data["billing_shipping_mismatch"] == 1)
    + 0.15 * (data["previous_chargebacks"] > 0)
)

probability = np.clip(probability, 0, 0.90)

data["chargeback"] = (
    np.random.random(N) < probability
).astype(int)

data.to_csv("transactions.csv", index=False)

print("Dataset created successfully!")
print()
print(data.head())
print()
print("Dataset shape:", data.shape)
print()
print("Chargeback distribution:")
print(data["chargeback"].value_counts())