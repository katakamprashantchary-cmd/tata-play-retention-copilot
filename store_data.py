
import pandas as pd
import sqlite3
import os

# Read cleaned CSV files
subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")
plans = pd.read_csv("data/clean/plans.csv")

# Create database folder
os.makedirs("data", exist_ok=True)

# Connect to SQLite database
conn = sqlite3.connect("data/tataplay.db")

# Store all three tables
subscribers.to_sql("subscribers", conn, if_exists="replace", index=False)
recharges.to_sql("recharges", conn, if_exists="replace", index=False)
plans.to_sql("plans", conn, if_exists="replace", index=False)

print("Database created successfully!")

# Verify table names and row counts
for table in ["subscribers", "recharges", "plans"]:
    count = pd.read_sql_query(
        f"SELECT COUNT(*) AS total FROM {table}", conn
    )
    print(table, ":", count.iloc[0]["total"], "rows")

conn.close()
