
import sqlite3
import pandas as pd

conn = sqlite3.connect("data/tataplay.db")

query = """
SELECT
    subscriber_id,
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
  AND LOWER(status) = 'success'
ORDER BY recharge_date, recharge_id;
"""

result = pd.read_sql_query(query, conn)

print("Top four subscribers in Kolkata:")
print(result.to_string(index=False))

conn.close()
