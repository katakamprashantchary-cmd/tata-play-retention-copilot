
-- Q1: Revenue by plan
SELECT
    p.plan_name,
    SUM(r.amount_inr) AS total_revenue,
    ROUND(AVG(r.amount_inr), 2) AS avg_revenue,
    COUNT(DISTINCT r.subscriber_id) AS subscribers
FROM recharges r
INNER JOIN subscribers s
    ON r.subscriber_id = s.subscriber_id
INNER JOIN plans p
    ON s.plan_id = p.plan_id
WHERE r.status = 'success'
GROUP BY p.plan_name
ORDER BY total_revenue DESC;


-- Q2: Subscribers who never successfully recharged
SELECT
    s.subscriber_id,
    s.city,
    s.tenure_months
FROM subscribers s
LEFT JOIN recharges r
    ON s.subscriber_id = r.subscriber_id
    AND r.status = 'success'
WHERE r.recharge_id IS NULL;


-- Q3: Ranking within each city
WITH subscriber_revenue AS (
    SELECT
        s.subscriber_id,
        s.city,
        COALESCE(SUM(r.amount_inr), 0) AS total
    FROM subscribers s
    LEFT JOIN recharges r
        ON s.subscriber_id = r.subscriber_id
        AND r.status = 'success'
    GROUP BY s.subscriber_id, s.city
)
SELECT
    city,
    subscriber_id,
    total,
    RANK() OVER (
        PARTITION BY city ORDER BY total DESC
    ) AS rank_value,
    DENSE_RANK() OVER (
        PARTITION BY city ORDER BY total DESC
    ) AS dense_rank_value,
    ROW_NUMBER() OVER (
        PARTITION BY city ORDER BY total DESC, subscriber_id
    ) AS row_number_value
FROM subscriber_revenue
ORDER BY city, total DESC, subscriber_id;


-- Q4: Running total for one subscriber
SELECT
    recharge_id,
    recharge_date,
    amount_inr,
    SUM(amount_inr) OVER (
        ORDER BY recharge_date, recharge_id
    ) AS running_total
FROM recharges
WHERE subscriber_id = 'TP00010'
AND status = 'success';
