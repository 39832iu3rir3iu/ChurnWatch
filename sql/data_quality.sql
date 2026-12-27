
-- ==================================================
-- CHURNWATCH
-- IBM TELCO DEMO - DATA QUALITY CHECKS
-- ==================================================


-- 1. Total Records and Columns Overview

SELECT
    COUNT(*) AS total_records,
    COUNT(DISTINCT customerID) AS unique_customers
FROM customers;


-- 2. Missing Customer IDs

SELECT
    COUNT(*) AS missing_customer_ids
FROM customers
WHERE customerID IS NULL
   OR TRIM(customerID) = '';


-- 3. Duplicate Customer IDs

SELECT
    customerID,
    COUNT(*) AS duplicate_count
FROM customers
GROUP BY customerID
HAVING COUNT(*) > 1;


-- 4. Missing Values in Important Columns

SELECT
    SUM(CASE WHEN gender IS NULL OR TRIM(gender) = ''
        THEN 1 ELSE 0 END) AS missing_gender,

    SUM(CASE WHEN Contract IS NULL OR TRIM(Contract) = ''
        THEN 1 ELSE 0 END) AS missing_contract,

    SUM(CASE WHEN InternetService IS NULL OR TRIM(InternetService) = ''
        THEN 1 ELSE 0 END) AS missing_internet_service,

    SUM(CASE WHEN Churn IS NULL OR TRIM(Churn) = ''
        THEN 1 ELSE 0 END) AS missing_churn,

    SUM(CASE WHEN MonthlyCharges IS NULL
        THEN 1 ELSE 0 END) AS missing_monthly_charges,

    SUM(CASE WHEN TotalCharges IS NULL
        THEN 1 ELSE 0 END) AS missing_total_charges

FROM customers;


-- 5. Invalid Churn Labels

SELECT
    Churn,
    COUNT(*) AS record_count
FROM customers
WHERE Churn IS NULL
   OR Churn NOT IN ('Yes', 'No')
GROUP BY Churn;


-- 6. Invalid Monthly Charges

SELECT
    customerID,
    MonthlyCharges
FROM customers
WHERE MonthlyCharges IS NULL
   OR MonthlyCharges < 0;


-- 7. Invalid Tenure Values

SELECT
    customerID,
    tenure
FROM customers
WHERE tenure IS NULL
   OR tenure < 0;


-- 8. Invalid Total Charges

SELECT
    customerID,
    TotalCharges
FROM customers
WHERE TotalCharges < 0;


-- 9. Invalid Gender Values

SELECT
    gender,
    COUNT(*) AS record_count
FROM customers
WHERE gender NOT IN ('Male', 'Female')
   OR gender IS NULL
GROUP BY gender;


-- 10. Duplicate or Inconsistent Category Values

SELECT
    Contract,
    COUNT(*) AS record_count
FROM customers
GROUP BY Contract
ORDER BY record_count DESC;


-- 11. Overall Churn Label Distribution

SELECT
    Churn,
    COUNT(*) AS record_count,

    ROUND(
        COUNT(*) * 100.0 /
        NULLIF((SELECT COUNT(*) FROM customers), 0),
        2
    ) AS percentage

FROM customers

GROUP BY Churn;


-- 12. Basic Numeric Data Summary

SELECT
    MIN(tenure) AS minimum_tenure,
    MAX(tenure) AS maximum_tenure,
    AVG(tenure) AS average_tenure,

    MIN(MonthlyCharges) AS minimum_monthly_charges,
    MAX(MonthlyCharges) AS maximum_monthly_charges,
    AVG(MonthlyCharges) AS average_monthly_charges

FROM customers;


-- ==================================================
-- END OF DATA QUALITY CHECKS
-- ==================================================
