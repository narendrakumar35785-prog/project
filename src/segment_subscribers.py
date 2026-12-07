
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os
# Load cleaned subscriber data
df = pd.read_csv("data/clean/subscribers.csv")

# Select features for clustering
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = df[features]

# Check for missing values
print("Missing values:")
print(X.isnull().sum())


# Standardise the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nScaled data shape:", X_scaled.shape)
print("\nFirst 5 scaled rows:")
print(X_scaled[:5])


# Test different numbers of clusters
for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    print(
        f"K={k} | Inertia={inertia:.2f} | "
        f"Silhouette={silhouette:.3f}"
    )



# Create the final K-Means model with 4 clusters
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

df["segment"] = kmeans.fit_predict(X_scaled)

# Display the number of subscribers in each cluster
print("\nCluster sizes:")
print(df["segment"].value_counts().sort_index())


# Analyse the characteristics of each cluster
cluster_summary = df.groupby("segment").agg(
    subscriber_count=("subscriber_id", "count"),
    avg_tenure=("tenure_months", "mean"),
    avg_watch_hours=("hours_watched_per_week", "mean"),
    avg_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
)

cluster_summary["churn_rate"] = (
    cluster_summary["churn_rate"] * 100
)

print("\nCluster Analysis:")
print(cluster_summary.round(2).to_string())



# Assign business names to the clusters
segment_names = {
    0: "Low Engagement",
    1: "Established",
    2: "Premium",
    3: "At-Risk"
}

df["segment_name"] = df["segment"].map(segment_names)

# Save the segmentation results
os.makedirs("outputs", exist_ok=True)

df.to_csv("outputs/segments.csv", index=False)

print("\nSegment names:")
print(df["segment_name"].value_counts())

print("\nSegmentation results saved successfully!")
print("File: outputs/segments.csv")
print("Total records:", len(df))
