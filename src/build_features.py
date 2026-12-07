
import pandas as pd
from features import build_feature_frame
# Load the cleaned datasets
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

# Set the feature calculation period
cutoff_date = pd.Timestamp("2026-03-31")
start_date = cutoff_date - pd.DateOffset(months=6)

# Convert recharge dates into datetime format
recharges["recharge_date"] = pd.to_datetime(recharges["recharge_date"])

# Keep recharge records from the last six months
recent_recharges = recharges[
    (recharges["recharge_date"] > start_date) &
    (recharges["recharge_date"] <= cutoff_date)
].copy()

# Count successful and failed recharges
recharge_counts = recent_recharges.pivot_table(
    index="subscriber_id",
    columns="status",
    values="recharge_id",
    aggfunc="count",
    fill_value=0
)

# Make sure both status columns exist
for status in ["success", "failed"]:
    if status not in recharge_counts.columns:
        recharge_counts[status] = 0

recharge_counts = recharge_counts.rename(columns={
    "success": "n_success_6m",
    "failed": "n_failed_6m"
})

recharge_counts = recharge_counts[
    ["n_success_6m", "n_failed_6m"]
]

# Find each subscriber's most recent successful recharge
successful_recharges = recharges[
    (recharges["status"] == "success") &
    (recharges["recharge_date"] <= cutoff_date)
]

last_recharge = successful_recharges.groupby(
    "subscriber_id"
)["recharge_date"].max()

# Calculate days since the last successful recharge
recency = (cutoff_date - last_recharge).dt.days
recency.name = "recency_days"

# Combine recharge counts and recency
recharge_features = recharge_counts.join(recency)

recharge_features = recharge_features.reset_index()

# Combine subscriber data with recharge features
features = build_feature_frame(
    subscribers,
    recharge_features
)

# Save the feature dataset
features.to_csv("data/clean/subscriber_features.csv", index=False)

print("Feature dataset created successfully!")
print("Shape:", features.shape)
print(features[[
    "subscriber_id",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]].head())

print("\nMissing recency values:", features["recency_days"].isna().sum())
