
import pandas as pd

# Load the raw subscriber data
df = pd.read_csv("data/raw/subscribers.csv")

# Display basic information
print("Dataset shape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types and missing values:")
print(df.info())

print("\nMissing values in each column:")
print(df.isnull().sum())

# Check exact duplicate rows
print("\nExact duplicate rows:")
print(df.duplicated().sum())

# Check duplicate subscriber IDs
print("\nDuplicate subscriber IDs:")
print(df["subscriber_id"].duplicated().sum())

# Check unique subscriber IDs
print("\nUnique subscriber IDs:")
print(df["subscriber_id"].nunique())


# Check invalid age values
print("\nAge values below 10:")
print((df["age"] < 10).sum())

print("\nAge values above 100:")
print((df["age"] > 100).sum())

print("\nDistinct city values:")
print(sorted(df["city"].dropna().unique()))

print("\nDistinct auto-renew values:")
print(sorted(df["auto_renew"].dropna().unique()))
