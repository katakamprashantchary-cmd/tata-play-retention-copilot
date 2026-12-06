
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import numpy as np

# Load clean subscriber data
subscribers = pd.read_csv("data/clean/subscribers.csv")

# Select the three columns for clustering
cluster_data = subscribers[
    [
        "tenure_months",
        "hours_watched_per_week",
        "monthly_recharge_inr"
    ]
]

# Standardise the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_data)

print("Original data shape:", cluster_data.shape)
print("Scaled data shape:", scaled_data.shape)
print("Data standardised successfully!")

# Test K values from 2 to 8

results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(scaled_data)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(scaled_data, labels)

    results.append({
        "K": k,
        "Inertia": round(inertia, 1),
        "Silhouette": round(silhouette, 3)
    })

results_table = pd.DataFrame(results)

print("\nK-MEANS CLUSTER RESULTS")
print(results_table)


# Final K-Means model with K=4

final_kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

cluster_labels = final_kmeans.fit_predict(scaled_data)

# Add cluster labels to subscriber data
subscribers["segment_id"] = cluster_labels

print("\nCLUSTER SIZES")
print(subscribers["segment_id"].value_counts().sort_index())

# TASK 2: PROFILE THE SEGMENTS

profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

print("\nSEGMENT PROFILE")
print(profile.round(2))

# Assign business names and actions

segment_names = {
    0: "Budget Viewers",
    1: "Regular Viewers",
    2: "Premium",
    3: "At-Risk"
}

segment_actions = {
    0: "Offer affordable recharge plans",
    1: "Recommend suitable plan upgrades",
    2: "Provide loyalty rewards and premium benefits",
    3: "Provide retention offers and personalised support"
}

profile["segment_name"] = profile["segment_id"].map(segment_names)
profile["recommended_action"] = profile["segment_id"].map(segment_actions)

print("\nFINAL SEGMENT PROFILE")
print(profile.round(2).to_string(index=False))


# Assign a new subscriber to a segment

new_subscriber = pd.DataFrame({
    "tenure_months": [4],
    "hours_watched_per_week": [15],
    "monthly_recharge_inr": [900]
})

# Standardise using the already fitted scaler
new_scaled = scaler.transform(new_subscriber)

# Calculate distance to each centroid
distances = final_kmeans.transform(new_scaled)[0]

nearest_segment = distances.argmin()

print("\nNEW SUBSCRIBER ASSIGNMENT")
print("Distances:", distances)
print("Nearest segment:", nearest_segment)
print("Predicted segment:", final_kmeans.predict(new_scaled)[0])
print("Segment name:", segment_names[nearest_segment])

# MANUAL EUCLIDEAN DISTANCE CALCULATION

centroids = final_kmeans.cluster_centers_

manual_distances = []

for centroid in centroids:
    distance = np.linalg.norm(new_scaled[0] - centroid)
    manual_distances.append(distance)

print("\nMANUAL DISTANCE VERIFICATION")
print("Distances:", manual_distances)
print("Nearest segment:", np.argmin(manual_distances))
print("KMeans prediction:", final_kmeans.predict(new_scaled)[0])


# CREATE SEGMENTS CSV

subscribers["segment_name"] = subscribers["segment_id"].map(
    segment_names
)

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments_output.to_csv(
    "outputs/segments.csv",
    index=False
)

print("\nSEGMENTS CSV CREATED")
print("Rows:", len(segments_output))
print("Columns:", list(segments_output.columns))
print(segments_output.head())
