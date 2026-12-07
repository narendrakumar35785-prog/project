
import pandas as pd

# Load recharge and subscriber data
recharges = pd.read_csv("data/raw/recharges.csv")
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("Original recharge records:", len(recharges))

# Remove duplicate records
recharges = recharges.drop_duplicates()

print("After removing duplicates:", len(recharges))

# Remove records with unknown subscribers
recharges = recharges[
    recharges["subscriber_id"].isin(subscribers["subscriber_id"])
].copy()

print("After removing orphan records:", len(recharges))

# Standardize recharge status
recharges["status"] = recharges["status"].str.strip().str.lower()

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Fill invalid amounts using subscriber monthly recharge amount
monthly_amount = subscribers.set_index("subscriber_id")[
    "monthly_recharge_inr"
]

missing_amounts = recharges["amount_inr"].isna()

recharges.loc[missing_amounts, "amount_inr"] = (
    recharges.loc[missing_amounts, "subscriber_id"]
    .map(monthly_amount)
)

# Convert recharge date to datetime
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# Save cleaned recharge data
recharges.to_csv("data/clean/recharges.csv", index=False)

print("\nCleaning completed!")
print("Final recharge records:", len(recharges))

print("\nStatus counts:")
print(recharges["status"].value_counts())

print("\nMissing values:")
print(recharges.isnull().sum())

print("\nSuccessful recharge amount:")
print(
    recharges.loc[
        recharges["status"] == "success", "amount_inr"
    ].sum()
)
