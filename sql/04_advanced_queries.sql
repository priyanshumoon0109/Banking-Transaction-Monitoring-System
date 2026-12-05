USE banking_analytics;

-- Advanced analysis queries. Requires MySQL 8.0+ (CTEs and window functions).
-- Run after 03_analysis_queries.sql. Dataset is synthetic; risk_flag is a rule-based label, not a fraud model.

-- 11. Risk flag rule check: what rule does risk_flag follow?
-- If min_flagged_amount > max_unflagged_amount, the flag behaves like a pure amount threshold.
SELECT MIN(CASE WHEN risk_flag = 1 THEN amount END) AS min_flagged_amount,
       MAX(CASE WHEN risk_flag = 0 THEN amount END) AS max_unflagged_amount
FROM transactions;

-- 12. How much of the business do flagged transactions represent?
SELECT SUM(risk_flag) AS flagged_transactions,
       ROUND(100.0 * SUM(risk_flag) / COUNT(*), 2) AS flagged_pct_of_transactions,
       ROUND(100.0 * SUM(CASE WHEN risk_flag = 1 THEN amount ELSE 0 END) / SUM(amount), 1) AS flagged_pct_of_value
FROM transactions;

-- 13. Flag rate and non-success rate by channel
SELECT channel,
       COUNT(*) AS transactions,
       SUM(risk_flag) AS flagged,
       ROUND(100.0 * SUM(risk_flag) / COUNT(*), 2) AS flag_rate_pct,
       ROUND(100.0 * SUM(status <> 'Success') / COUNT(*), 2) AS non_success_rate_pct
FROM transactions
GROUP BY channel
ORDER BY flag_rate_pct DESC;

-- 14. Month-over-month growth in successful transaction value (CTE + LAG)
WITH monthly AS (
    SELECT DATE_FORMAT(transaction_date, '%Y-%m') AS month,
           SUM(amount) AS monthly_value
    FROM transactions
    WHERE status = 'Success'
    GROUP BY DATE_FORMAT(transaction_date, '%Y-%m')
)
SELECT month,
       monthly_value,
       LAG(monthly_value) OVER (ORDER BY month) AS previous_month_value,
       ROUND(100.0 * (monthly_value - LAG(monthly_value) OVER (ORDER BY month))
             / NULLIF(LAG(monthly_value) OVER (ORDER BY month), 0), 2) AS mom_growth_pct
FROM monthly
ORDER BY month;

-- 15. Running (cumulative) successful transaction value by month
WITH monthly AS (
    SELECT DATE_FORMAT(transaction_date, '%Y-%m') AS month,
           SUM(amount) AS monthly_value
    FROM transactions
    WHERE status = 'Success'
    GROUP BY DATE_FORMAT(transaction_date, '%Y-%m')
)
SELECT month,
       monthly_value,
       SUM(monthly_value) OVER (ORDER BY month) AS cumulative_value
FROM monthly
ORDER BY month;

-- 16. Top 3 customers per channel by successful value (DENSE_RANK)
SELECT channel, customer_id, total_value, value_rank
FROM (
    SELECT channel,
           customer_id,
           SUM(amount) AS total_value,
           DENSE_RANK() OVER (PARTITION BY channel ORDER BY SUM(amount) DESC) AS value_rank
    FROM transactions
    WHERE status = 'Success'
    GROUP BY channel, customer_id
) ranked
WHERE value_rank <= 3
ORDER BY channel, value_rank;

-- 17. Transactions above 3x the customer's own average (customer-level outliers)
WITH customer_avg AS (
    SELECT customer_id, AVG(amount) AS avg_amount
    FROM transactions
    WHERE status = 'Success'
    GROUP BY customer_id
)
SELECT t.transaction_id, t.customer_id, t.channel, t.amount,
       ROUND(a.avg_amount, 2) AS customer_avg_amount,
       ROUND(t.amount / a.avg_amount, 2) AS times_customer_avg,
       t.risk_flag
FROM transactions t
JOIN customer_avg a ON t.customer_id = a.customer_id
WHERE t.status = 'Success'
  AND t.amount > 3 * a.avg_amount
ORDER BY times_customer_avg DESC;

-- 18. How many customer-level outliers does the flat amount rule miss?
WITH customer_avg AS (
    SELECT customer_id, AVG(amount) AS avg_amount
    FROM transactions
    WHERE status = 'Success'
    GROUP BY customer_id
)
SELECT COUNT(*) AS outlier_transactions,
       SUM(t.risk_flag = 1) AS already_flagged,
       SUM(t.risk_flag = 0) AS missed_by_amount_rule
FROM transactions t
JOIN customer_avg a ON t.customer_id = a.customer_id
WHERE t.status = 'Success'
  AND t.amount > 3 * a.avg_amount;

-- 19. Velocity check: the same customer makes 3+ transactions within 24 hours (self-join)
-- txns_in_24h counts the starting transaction and every later one in the next 24 hours.
SELECT a.customer_id, a.transaction_id, a.transaction_date,
       COUNT(*) AS txns_in_24h
FROM transactions a
JOIN transactions b
  ON a.customer_id = b.customer_id
 AND b.transaction_date >= a.transaction_date
 AND b.transaction_date <= DATE_ADD(a.transaction_date, INTERVAL 24 HOUR)
GROUP BY a.customer_id, a.transaction_id, a.transaction_date
HAVING COUNT(*) >= 3
ORDER BY txns_in_24h DESC, a.customer_id;

-- 20. City value with share of total and rank (window over aggregates)
SELECT c.city,
       SUM(t.amount) AS city_value,
       ROUND(100.0 * SUM(t.amount) / SUM(SUM(t.amount)) OVER (), 2) AS value_share_pct,
       RANK() OVER (ORDER BY SUM(t.amount) DESC) AS value_rank
FROM customers c
JOIN transactions t ON c.customer_id = t.customer_id
WHERE t.status = 'Success'
GROUP BY c.city
ORDER BY value_rank;
