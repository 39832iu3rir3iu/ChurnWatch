
-- ==================================================
-- CHURNWATCH
-- IBM TELCO DEMO DATASET - ANALYSIS QUERIES
-- These queries are specific to the IBM Telco schema.
-- They are not intended for arbitrary uploaded datasets.
-- ==================================================


-- 1. Overall Customer Churn Summary

SELECT
    COUNT(*) AS total_customers,

    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,

    SUM(CASE WHEN Churn = 'No' THEN 1 ELSE 0 END)
        AS retained_customers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0
        / NULLIF(
            SUM(CASE WHEN Churn IN ('Yes', 'No') THEN 1 ELSE 0 END),
            0
        ),
        2
    ) AS churn_rate

FROM customers;


-- 2. Contract-wise Churn Analysis

SELECT
    Contract,

    COUNT(*) AS total_customers,

    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0
        / NULLIF(
            SUM(CASE WHEN Churn IN ('Yes', 'No') THEN 1 ELSE 0 END),
            0
        ),
        2
    ) AS churn_rate

FROM customers

GROUP BY Contract

ORDER BY churn_rate DESC;


-- 3. Payment Method-wise Churn Analysis

SELECT
    PaymentMethod,

    COUNT(*) AS total_customers,

    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0
        / NULLIF(
            SUM(CASE WHEN Churn IN ('Yes', 'No') THEN 1 ELSE 0 END),
            0
        ),
        2
    ) AS churn_rate

FROM customers

GROUP BY PaymentMethod

ORDER BY churn_rate DESC;


-- 4. Monthly Revenue by Contract

SELECT
    Contract,

    COUNT(*) AS total_customers,

    ROUND(SUM(MonthlyCharges), 2)
        AS total_monthly_revenue,

    ROUND(AVG(MonthlyCharges), 2)
        AS average_monthly_charges

FROM customers

GROUP BY Contract

ORDER BY total_monthly_revenue DESC;


-- 5. Tenure Group Analysis

SELECT
    CASE
        WHEN tenure <= 12 THEN '0-12 Months'
        WHEN tenure <= 24 THEN '13-24 Months'
        WHEN tenure <= 48 THEN '25-48 Months'
        ELSE '49+ Months'
    END AS tenure_group,

    COUNT(*) AS total_customers,

    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        AS churned_customers,

    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)
        * 100.0
        / NULLIF(
            SUM(CASE WHEN Churn IN ('Yes', 'No') THEN 1 ELSE 0 END),
            0
        ),
        2
    ) AS churn_rate

FROM customers

WHERE tenure IS NOT NULL

GROUP BY tenure_group

ORDER BY MIN(tenure);


-- 6. High-Value Churned Customers

SELECT
    customerID,
    Contract,
    tenure,
    MonthlyCharges,
    TotalCharges,
    PaymentMethod

FROM customers

WHERE Churn = 'Yes'

  AND MonthlyCharges >= (
      SELECT AVG(MonthlyCharges)
      FROM customers
  )

ORDER BY MonthlyCharges DESC;


-- ==================================================
-- END OF IBM TELCO ANALYSIS QUERIES
-- ==================================================
