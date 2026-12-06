
import pandas as pd
import os

# Load raw subscribers data
df = pd.read_csv("data/raw/subscribers.csv")

print("Original rows:", len(df))

# 1. Remove exact duplicate rows
df = df.drop_duplicates()
print("After removing duplicates:", len(df))

# 2. Standardise city names
df["city"] = df["city"].str.strip().str.lower()

city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

df["city"] = df["city"].map(city_mapping)

# 3. Standardise auto_renew
df["auto_renew"] = (
    df["auto_renew"]
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# 4. Convert age to numeric
df["age"] = pd.to_numeric(df["age"], errors="coerce")

# 5. Invalid ages become missing values
df.loc[(df["age"] < 10) | (df["age"] > 100), "age"] = float("nan")

# 6. Save cleaned subscribers
os.makedirs("data/clean", exist_ok=True)

df.to_csv("data/clean/subscribers.csv", index=False)

# 7. Print validation results
print("\n--- CLEANING REPORT ---")
print("Final rows:", len(df))

print("\nCity counts:")
print(df["city"].value_counts())

print("\nAuto renew counts:")
print(df["auto_renew"].value_counts())

print("\nMissing age:", df["age"].isna().sum())
print("Missing payment mode:", df["payment_mode"].isna().sum())

print("\nChurned subscribers:", df["churned"].sum())
print("Churn percentage:", round(df["churned"].mean() * 100, 2))

print("\nClean subscribers file saved successfully!")


# ==========================================
# TASK 4: CLEAN RECHARGES
# ==========================================

# Load raw recharge data
recharges = pd.read_csv("data/raw/recharges.csv")

# Load cleaned subscribers
subscribers = pd.read_csv("data/clean/subscribers.csv")

print("\n--- RECHARGE CLEANING ---")
print("Original rows:", len(recharges))

# 1. Remove exact duplicates
recharges = recharges.drop_duplicates()
print("After removing duplicates:", len(recharges))

# 2. Remove invalid subscriber IDs
valid_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

print("After removing invalid IDs:", len(recharges))

# 3. Convert status to lowercase
recharges["status"] = recharges["status"].str.strip().str.lower()

# 4. Convert amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# 5. Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges["amount_inr"].isna()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

print("Amounts rebuilt:", invalid_amounts.sum())

# 6. Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# 7. Save clean recharges
recharges.to_csv(
    "data/clean/recharges.csv", index=False
)

# 8. Save clean plans
plans = pd.read_csv("data/raw/plans.csv")
plans.to_csv("data/clean/plans.csv", index=False)

# 9. Final report
print("\n--- FINAL RECHARGE REPORT ---")
print("Final rows:", len(recharges))

print("\nStatus counts:")
print(recharges["status"].value_counts())

successful = recharges[
    recharges["status"] == "success"
]

print("\nSuccessful recharge amount:",
      successful["amount_inr"].sum())

print("\nClean recharge and plans files saved!")

