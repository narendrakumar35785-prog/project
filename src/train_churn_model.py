
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# Load the feature dataset
df = pd.read_csv("data/clean/subscriber_features.csv")


# Separate target and subscriber IDs
y = df["churned"]
subscriber_ids = df["subscriber_id"]


# Define numeric features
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


# Define categorical features
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]


# Combine selected features
X = df[numeric_features + categorical_features]


# Split into training (80%) and testing (20%)
X_train_full, X_test, y_train_full, y_test, ids_train_full, test_ids = train_test_split(
    X,
    y,
    subscriber_ids,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Split remaining data into training (75%) and validation (25%)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)


# Preprocessing for numeric features
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# Preprocessing for categorical features
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# Combine preprocessing pipelines
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# Fit preprocessing only on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Apply the same preprocessing to validation and test data
X_val_processed = preprocessor.transform(X_val)
X_test_processed = preprocessor.transform(X_test)


# Check processed datasets
print("\nPreprocessing results:")
print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Testing shape:", X_test_processed.shape)

print("\nMissing values after preprocessing:")
print("Training:", pd.isna(X_train_processed).sum())
print("Validation:", pd.isna(X_val_processed).sum())
print("Testing:", pd.isna(X_test_processed).sum())


# Display dataset sizes
print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

print("\nChurn counts:")
print("Training:", y_train.value_counts().to_dict())
print("Validation:", y_val.value_counts().to_dict())
print("Testing:", y_test.value_counts().to_dict())


# Define baseline models
models = {
    "Majority Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42)
}


# Store model evaluation results
results = []


# Train and evaluate each model
for name, model in models.items():

    model.fit(X_train_processed, y_train)

    predictions = model.predict(X_val_processed)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(y_val, predictions, zero_division=0)
    recall = recall_score(y_val, predictions, zero_division=0)
    f1 = f1_score(y_val, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 3),
        "Precision": round(precision, 3),
        "Recall": round(recall, 3),
        "F1 Score": round(f1, 3)
    })


# Display model comparison
results_df = pd.DataFrame(results)

print("\nModel Comparison on Validation Data:")
print(results_df.to_string(index=False))


# Compare training and validation F1 scores
print("\nTraining vs Validation F1:")

for name, model in models.items():

    train_predictions = model.predict(X_train_processed)
    val_predictions = model.predict(X_val_processed)

    train_f1 = f1_score(y_train, train_predictions)
    val_f1 = f1_score(y_val, val_predictions)

    print(
        f"{name}: "
        f"Training F1 = {train_f1:.3f}, "
        f"Validation F1 = {val_f1:.3f}"
    )


# Compare Decision Tree depths
print("\nDecision Tree depth comparison:")

for depth in range(1, 11):

    tree = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    tree.fit(X_train_processed, y_train)

    predictions = tree.predict(X_val_processed)

    score = f1_score(y_val, predictions)

    print(f"Depth {depth}: Validation F1 = {score:.3f}")


# Set up cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# Logistic Regression parameter search
logistic_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

logistic_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)

print("\nLogistic Regression tuning:")
print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_, 3))


# Random Forest parameter search
rf_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)

print("\nRandom Forest tuning:")
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))


# Get churn probabilities on validation data
logistic_probabilities = (
    logistic_search.best_estimator_.predict_proba(X_val)[:, 1]
)

rf_probabilities = (
    rf_search.best_estimator_.predict_proba(X_val)[:, 1]
)


# Calculate business cost for each threshold
def calculate_cost(y_true, probabilities, threshold):

    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    cost = (fn * 1200) + (fp * 300)

    return cost, tn, fp, fn, tp


# Test thresholds from 0.10 to 0.90
thresholds = [
    round(i / 100, 2)
    for i in range(10, 95, 5)
]


# Compare thresholds for both models
for model_name, probabilities in [
    ("Logistic Regression", logistic_probabilities),
    ("Random Forest", rf_probabilities)
]:

    print(f"\n{model_name} threshold comparison:")

    best_result = None

    for threshold in thresholds:

        cost, tn, fp, fn, tp = calculate_cost(
            y_val,
            probabilities,
            threshold
        )

        print(
            f"Threshold: {threshold:.2f} | "
            f"Cost: Rs.{cost} | "
            f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}"
        )

        if best_result is None or cost < best_result[0]:
            best_result = (cost, threshold)

    print("Best threshold:", best_result[1])
    print("Minimum validation cost:", best_result[0])


# Select the model with the lowest validation cost
best_model = rf_search.best_estimator_
best_threshold = 0.30

print("\nSelected Model: Random Forest")
print("Selected Threshold:", best_threshold)


# Evaluate the selected model on test data
test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)


# Calculate test results
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

test_cost = (fn * 1200) + (fp * 300)

print("\nFinal Test Results:")
print("Accuracy:", round(accuracy_score(y_test, test_predictions), 3))
print("Precision:", round(precision_score(y_test, test_predictions), 3))
print("Recall:", round(recall_score(y_test, test_predictions), 3))
print("F1 Score:", round(f1_score(y_test, test_predictions), 3))

print("\nConfusion Matrix:")
print("TN:", tn, "FP:", fp)
print("FN:", fn, "TP:", tp)

print("Total Business Cost: Rs.", test_cost)


# Create the outputs folder
os.makedirs("outputs", exist_ok=True)


# Save the trained model and selected threshold
joblib.dump(
    {
        "model": best_model,
        "threshold": best_threshold
    },
    "outputs/churn_model.joblib"
)


# Create the test prediction dataset
test_scores = pd.DataFrame({
    "subscriber_id": test_ids.reset_index(drop=True),
    "churn_probability": test_probabilities,
    "churned": test_predictions
})


# Save test predictions
test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)


print("\nModel and predictions saved successfully!")
print("Model: outputs/churn_model.joblib")
print("Predictions: outputs/test_scores.csv")
print("Prediction rows:", len(test_scores))
