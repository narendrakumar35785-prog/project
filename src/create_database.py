
import pandas as pd
import sqlite3

# Load the cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Connect to the SQLite database
conn = sqlite3.connect("data/tataplay.db")

# Store the datasets as database tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

# Check the tables
cursor = conn.cursor()

cursor.execute(
    "SELECT name FROM sqlite_master WHERE type='table'"
)

print("Tables created:")
for table in cursor.fetchall():
    print(table[0])


# Check the number of records in each table
for table in ["subscribers", "recharges", "plans"]:
    cursor.execute(f"SELECT COUNT(*) FROM {table}")
    count = cursor.fetchone()[0]
    print(f"{table}: {count} records")


# Close the connection
conn.close()

print("\nDatabase created successfully!")

