
-- Query 1: Calculate successful recharge revenue by plan

SELECT
    p.plan_id,
    p.plan_name,
    COUNT(r.recharge_id) AS total_recharges,
    SUM(r.amount_inr) AS total_revenue
FROM plans p
JOIN subscribers s
    ON p.plan_id = s.plan_id
JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
WHERE LOWER(r.status) = 'success'
GROUP BY p.plan_id, p.plan_name
ORDER BY total_revenue DESC;


-- Query 2: Find subscribers who have never had a successful recharge

SELECT
    s.subscriber_id,
    s.city,
    s.plan_id,
    s.tenure_months
FROM subscribers s
WHERE NOT EXISTS (
    SELECT 1
    FROM recharges r
    WHERE r.subscriber_id = s.subscriber_id
      AND LOWER(r.status) = 'success'
)
ORDER BY s.subscriber_id;


-- Query 3: Rank subscribers by successful recharge amount within each city

WITH subscriber_spend AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND LOWER(r.status) = 'success'
    GROUP BY s.subscriber_id, s.city
),

ranked_subscribers AS (
    SELECT
        subscriber_id,
        city,
        total,
        RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS spend_rank,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY total DESC
        ) AS dense_spend_rank,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY total DESC, subscriber_id
        ) AS row_num
    FROM subscriber_spend
)

SELECT *
FROM ranked_subscribers
WHERE city = 'Kolkata'
  AND row_num <= 4
ORDER BY row_num;


-- Query 4: Running total of successful recharges for TP00010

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