
import sqlite3
import pandas as pd

# Connect to database
conn = sqlite3.connect("data/tataplay.db")

# Read SQL queries
with open("sql/queries.sql", "r") as file:
    sql_text = file.read()

queries = [
    q.strip()
    for q in sql_text.split(";")
    if q.strip()
]

# Q1: Revenue by plan
print("\n========== Q1: REVENUE BY PLAN ==========")
q1 = pd.read_sql_query(queries[0], conn)
print(q1.to_string(index=False))

# Q2: Never successfully recharged
print("\n========== Q2: NEVER RECHARGED ==========")
q2 = pd.read_sql_query(queries[1], conn)
print("Total subscribers:", len(q2))
print(q2.head().to_string(index=False))

# Q3: Ranking within each city
print("\n========== Q3: CITY RANKING ==========")
q3 = pd.read_sql_query(queries[2], conn)

print("\nSubscribers with rank 1 by city:")
print(
    q3[q3["rank_value"] == 1]
    .groupby("city")["subscriber_id"]
    .count()
)

print("\nKolkata top 5:")
print(
    q3[q3["city"] == "Kolkata"]
    .head(5)
    .to_string(index=False)
)

# Q4: Running total
print("\n========== Q4: RUNNING TOTAL ==========")
q4 = pd.read_sql_query(queries[3], conn)
print(q4.to_string(index=False))

if not q4.empty:
    print("\nFinal running total:", q4["running_total"].iloc[-1])

conn.close()
