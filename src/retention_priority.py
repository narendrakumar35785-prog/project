
import pandas as pd
import joblib

# Load existing churn predictions
churn_scores = pd.read_csv("outputs/test_scores.csv")

# Load subscriber features
subscribers = pd.read_csv("data/clean/subscriber_features.csv")

# Load customer segments
segments = pd.read_csv("outputs/segments.csv")

# Load the trained Ridge regression model
revenue_model = joblib.load("outputs/revenue_model.joblib")

# Select the features used by the revenue model
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Get the same 480 subscribers used in churn testing
test_subscribers = churn_scores.merge(
    subscribers[["subscriber_id"] + features],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Predict next-cycle recharge
test_subscribers["predicted_next_recharge_inr"] = (
    revenue_model.predict(test_subscribers[features])
)

# Calculate revenue at risk
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"]
    * test_subscribers["predicted_next_recharge_inr"]
)

# Add customer segment names
test_subscribers = test_subscribers.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Select final columns
priority = test_subscribers[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
].copy()

# Sort customers by revenue at risk
priority = priority.sort_values(
    "revenue_at_risk_inr",
    ascending=False
)




# Select the 15 highest-priority subscribers
top_15 = priority.head(15).copy()

# Save only the top 15 subscribers
top_15.to_csv("outputs/retention_priority.csv", index=False)

print("Retention priority file created successfully!")
print("Total records:", len(top_15))

print(
    "Revenue at risk for top 15: Rs.",
    round(top_15["revenue_at_risk_inr"].sum(), 2)
)

print(
    "Actual churners in top 15:",
    int(top_15["churned"].sum())
)

print("\nTop 5 priority subscribers:")
print(top_15.head().to_string(index=False))
