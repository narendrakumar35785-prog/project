
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
# Load the saved model
saved_data = joblib.load("outputs/churn_model.joblib")

model = saved_data["model"]
threshold = saved_data["threshold"]

# Load the test dataset
df = pd.read_csv("data/clean/subscriber_features.csv")

numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

X = df[numeric_features + categorical_features]
y = df["churned"]
subscriber_ids = df["subscriber_id"]

# Recreate the same test split
X_train_full, X_test, y_train_full, y_test, ids_train, test_ids = (
    train_test_split(
        X,
        y,
        subscriber_ids,
        test_size=0.20,
        random_state=42,
        stratify=y
    )
)

# Generate predictions using the saved model
probabilities = model.predict_proba(X_test)[:, 1]
predictions = (probabilities >= threshold).astype(int)

# Load previously saved predictions
saved_predictions = pd.read_csv("outputs/test_scores.csv")

# Check whether predictions match
print("Probability match:",
      np.allclose(
          probabilities,
          saved_predictions["churn_probability"].to_numpy()
      ))

print("Prediction match:",
      np.array_equal(
          predictions,
          saved_predictions["churned"].to_numpy()
      ))

print("Threshold:", threshold)
print("Test rows:", len(test_ids))
