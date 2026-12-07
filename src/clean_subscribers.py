
import pandas as pd

# 1. Load original subscriber data
df = pd.read_csv("data/raw/subscribers.csv")

print("Original rows:", len(df))

# 2. Remove exact duplicate rows
df = df.drop_duplicates()

print("Rows after removing duplicates:", len(df))

# 3. Standardize city names
df["city"] = df["city"].str.strip().str.title()

city_mapping = {
    "Bangalore": "Bengaluru",
    "Bombay": "Mumbai",
    "Madras": "Chennai",
    "Calcutta": "Kolkata",
    "New Delhi": "Delhi",
    "Hyd": "Hyderabad"
}

df["city"] = df["city"].replace(city_mapping)

# 4. Standardize auto-renew values
df["auto_renew"] = (
    df["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# 5. Convert invalid ages into missing values
df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = pd.NA

# 6. Save cleaned data
df.to_csv("data/clean/subscribers.csv", index=False)

print("\nCleaning completed!")
print("Final rows:", len(df))
print("\nMissing values:")
print(df.isnull().sum())

print("\nCity counts:")
print(df["city"].value_counts())

print("\nAuto-renew counts:")
print(df["auto_renew"].value_counts())

print("\nChurn count:")
print(df["churned"].sum())
