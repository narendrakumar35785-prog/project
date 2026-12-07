
import pandas as pd

# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select viewing-related features
features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# Calculate correlation matrix
correlation_matrix = df[features].corr()

print("Correlation Matrix:")
print(correlation_matrix.round(3).to_string())

# Find highly correlated feature pairs
print("\nHighly correlated feature pairs:")

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                f"{features[i]} and {features[j]}: "
                f"{correlation:.3f}"
            )
