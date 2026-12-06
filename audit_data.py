
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")


def audit_data(df, name):
    print(f"\n{'=' * 50}")
    print(f"AUDIT REPORT: {name}")
    print("=" * 50)

    print("\nShape:", df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing = pd.DataFrame({
        "Missing Count": df.isnull().sum(),
        "Missing Percentage": (df.isnull().mean() * 100).round(2)
    })
    print(missing)

    print("\nExact Duplicate Rows:", df.duplicated().sum())


# Audit subscribers
audit_data(subscribers, "SUBSCRIBERS")

print("\nDistinct Subscriber IDs:",
      subscribers["subscriber_id"].nunique())

print("Invalid Ages:",
      ((pd.to_numeric(subscribers["age"], errors="coerce") < 10) |
       (pd.to_numeric(subscribers["age"], errors="coerce") > 100)).sum())

print("\nCity Spellings:")
print(subscribers["city"].value_counts(dropna=False))

print("\nAuto Renew Spellings:")
print(subscribers["auto_renew"].value_counts(dropna=False))


# Audit recharges
audit_data(recharges, "RECHARGES")

print("\nDistinct Recharge IDs:",
      recharges["recharge_id"].nunique())

amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print("Invalid Amount Values:", amounts.isna().sum())

print("\nRecharge Status Spellings:")
print(recharges["status"].value_counts(dropna=False))

orphan_ids = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)
print("\nRows with non-existing Subscriber IDs:",
      orphan_ids.sum())
