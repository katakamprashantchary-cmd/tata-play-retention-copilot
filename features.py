import sqlite3
import pandas as pd
def build_features(subscriber_ids, db_path="data/tataplay.db"):
    """Build recharge features for the given subscribers using SQLite."""
    placeholders = ",".join("?" for _ in subscriber_ids)

    query = f"""
    SELECT subscriber_id,
        SUM(CASE WHEN LOWER(status) = 'success'
            AND DATE(recharge_date) >= '2025-10-01'
            THEN 1 ELSE 0 END) AS n_success_6m,
        SUM(CASE WHEN LOWER(status) = 'failed'
            AND DATE(recharge_date) >= '2025-10-01'
            THEN 1 ELSE 0 END) AS n_failed_6m,
        MAX(CASE WHEN LOWER(status) = 'success'
            THEN DATE(recharge_date) END) AS last_success_date
    FROM recharges
    WHERE DATE(recharge_date) <= '2026-03-31'
    AND subscriber_id IN ({placeholders})
    GROUP BY subscriber_id
    """

    with sqlite3.connect(db_path) as connection:
        features = pd.read_sql_query(
            query, connection, params=list(subscriber_ids)
        )

    requested = pd.DataFrame({"subscriber_id": subscriber_ids})
    features = requested.merge(features, on="subscriber_id", how="left")

    features["n_success_6m"] = features["n_success_6m"].fillna(0)
    features["n_failed_6m"] = features["n_failed_6m"].fillna(0)

    features["recency_days"] = (
        pd.Timestamp("2026-03-31")
        - pd.to_datetime(features["last_success_date"])
    ).dt.days

    return features.drop(columns=["last_success_date"])