import pandas as pd
import joblib

# Load the required data
subscribers = pd.read_csv("data/clean/subscribers.csv")
test_scores = pd.read_csv("outputs/test_scores.csv")
segments = pd.read_csv("outputs/segments.csv")

# Load the best Ridge model
ridge_model = joblib.load("outputs/ridge_model.joblib")

print("Subscribers:", subscribers.shape)
print("Test scores:", test_scores.shape)
print("Segments:", segments.shape)

print("\nTest score columns:")
print(test_scores.columns.tolist())

print("\nSubscriber columns:")
print(subscribers.columns.tolist())

feature_columns = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

test_subscribers = test_scores.merge(
    subscribers[["subscriber_id"] + feature_columns],
    on="subscriber_id",
    how="left"
)

X_test = test_subscribers[feature_columns]

print("\nREVENUE RISK DATA")
print("Number of test subscribers:", len(test_subscribers))
print("Number of features:", len(feature_columns))
print("Missing feature values:")
print(X_test.isnull().sum())

# Predict next-cycle recharge for all 480 test subscribers
predicted_recharge = ridge_model.predict(X_test)

test_subscribers["predicted_next_recharge_inr"] = predicted_recharge

print("\nRECHARGE PREDICTIONS")
print(test_subscribers[
    ["subscriber_id", "predicted_next_recharge_inr"]
].head())

print("Total predictions:", len(predicted_recharge))
# Calculate revenue at risk
test_subscribers["revenue_at_risk_inr"] = (
    test_subscribers["churn_probability"] *
    test_subscribers["predicted_next_recharge_inr"]
)

# Add segment information
test_subscribers = test_subscribers.merge(
    segments[["subscriber_id", "segment_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

print("\nREVENUE AT RISK")
print(test_subscribers[
    ["subscriber_id", "churn_probability",
     "predicted_next_recharge_inr",
     "revenue_at_risk_inr", "segment_name", "churned"]
].head())

# Select the top 15 subscribers by revenue at risk
priority_list = test_subscribers.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15)

# Keep only the required columns
priority_list = priority_list[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save the priority list
priority_list.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

print("\nTOP 15 SUBSCRIBERS")
print(priority_list.to_string(index=False))

print("\nTotal revenue at risk:")
print(round(priority_list["revenue_at_risk_inr"].sum(), 2))

print(
    "Number of subscribers who actually churned:",
    priority_list["churned"].sum()
)