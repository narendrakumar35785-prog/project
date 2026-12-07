import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select subscribers who have not churned
df = df[df["churned"] == 0].copy()

# Select input features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = df[features]

# Target variable
y = df["next_cycle_recharge_inr"]

print("Dataset shape:", df.shape)
print("\nFeature shape:", X.shape)
print("Target missing values:", y.isna().sum())



from sklearn.model_selection import train_test_split

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# Create regression models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(max_iter=10000)
}

# Train and evaluate each model
for name, model in models.items():

    pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2 Score:", round(r2, 4))



# Define alpha values to test
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Create Ridge pipeline
ridge_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

# Tune Ridge using cross-validation
ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_search.fit(X_train, y_train)

print("\nRidge Regression Tuning:")
print("Best alpha:", ridge_search.best_params_)
print("Best CV R2:", round(ridge_search.best_score_, 4))


# Create Lasso pipeline
lasso_pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Tune Lasso using cross-validation
lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_search.fit(X_train, y_train)

print("\nLasso Regression Tuning:")
print("Best alpha:", lasso_search.best_params_)
print("Best CV R2:", round(lasso_search.best_score_, 4))



# Examine Lasso feature coefficients
best_lasso = lasso_search.best_estimator_

lasso_coefficients = pd.DataFrame({
    "feature": features,
    "coefficient": best_lasso.named_steps["model"].coef_
})

print("\nLasso Feature Coefficients:")
print(lasso_coefficients.to_string(index=False))

# Identify features removed by Lasso
removed_features = lasso_coefficients[
    lasso_coefficients["coefficient"] == 0
]

print("\nFeatures removed by Lasso:")
print(removed_features["feature"].tolist())



# Compare coefficient stability using five training samples
linear_coefficients = []
ridge_coefficients = []

for seed in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=seed)
    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_pipeline.fit(X_sample, y_sample)

    linear_coef = linear_pipeline.named_steps["model"].coef_[
        features.index("hours_watched_per_week")
    ]
    linear_coefficients.append(linear_coef)

    # Ridge Regression with alpha 30
    ridge_pipeline = Pipeline(steps=[
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_pipeline.fit(X_sample, y_sample)

    ridge_coef = ridge_pipeline.named_steps["model"].coef_[
        features.index("hours_watched_per_week")
    ]
    ridge_coefficients.append(ridge_coef)


print("\nCoefficient Stability:")
print("Linear coefficients:", linear_coefficients)
print("Ridge coefficients:", ridge_coefficients)

print(
    "Linear coefficient standard deviation:",
    round(pd.Series(linear_coefficients).std(), 4)
)

print(
    "Ridge coefficient standard deviation:",
    round(pd.Series(ridge_coefficients).std(), 4)
)


# Save the best Ridge model
import joblib

joblib.dump(
    ridge_search.best_estimator_,
    "outputs/revenue_model.joblib"
)

print("\nBest Ridge model saved successfully!")