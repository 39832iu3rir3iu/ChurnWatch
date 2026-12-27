
-- ============================================
-- CHURNWATCH DATABASE SCHEMA
-- ============================================

-- Prediction history table
-- Dataset-specific predictions are identified
-- through dataset_key.

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGINT NOT NULL AUTO_INCREMENT,

    customer_id VARCHAR(255) NULL,

    churn_probability DECIMAL(10, 8) NULL,

    risk_category VARCHAR(50) NULL,

    model_name VARCHAR(255) NULL,

    prediction_type VARCHAR(100) NULL,

    prediction_date DATETIME DEFAULT CURRENT_TIMESTAMP,

    dataset_key VARCHAR(64) NULL,

    PRIMARY KEY (prediction_id),

    INDEX idx_predictions_dataset_key (dataset_key),

    INDEX idx_predictions_date (prediction_date)

) ENGINE=InnoDB
  DEFAULT CHARSET=utf8mb4
  COLLATE=utf8mb4_unicode_ci;


-- ============================================
-- END OF SCHEMA
-- ============================================
