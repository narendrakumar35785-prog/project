
import pandas as pd

# Load raw recharge data
df = pd.read_csv("data/raw/recharges.csv")

print("Dataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn information:")
print(df.info())

print("\nMissing values:")
print(df.isnull().sum())

# Exact duplicate rows
print("\nExact duplicate rows:")
print(df.duplicated().sum())

# Unique recharge IDs
print("\nUnique recharge IDs:")
print(df["recharge_id"].nunique())

# Status values
print("\nDistinct status values:")
print(sorted(df["status"].dropna().unique()))

# Amount values that are not plain numbers
amount = pd.to_numeric(df["amount_inr"], errors="coerce")
print("\nInvalid amount values:")
print(amount.isna().sum())

# Orphan subscriber IDs
subscribers = pd.read_csv("data/clean/subscribers.csv")
orphan_ids = ~df["subscriber_id"].isin(subscribers["subscriber_id"])

print("\nOrphan recharge records:")
print(orphan_ids.sum())
