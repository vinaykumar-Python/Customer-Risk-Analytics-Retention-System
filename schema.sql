CREATE DATABASE IF NOT EXISTS churn_db;
USE churn_db;

-- Optional complete reference schema for the default MYSQL_DATABASE.
-- The Flask application also creates and migrates these tables on startup.
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(80) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    role VARCHAR(30) NOT NULL DEFAULT 'admin',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS customers (
    id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id VARCHAR(100) NOT NULL UNIQUE,
    gender VARCHAR(30),
    senior_citizen INT,
    partner VARCHAR(20),
    dependents VARCHAR(20),
    tenure INT,
    phone_service VARCHAR(30),
    multiple_lines VARCHAR(40),
    service_type VARCHAR(40),
    online_security VARCHAR(30),
    online_backup VARCHAR(30),
    device_protection VARCHAR(30),
    tech_support VARCHAR(30),
    streaming_tv VARCHAR(30),
    streaming_movies VARCHAR(30),
    contract_type VARCHAR(40),
    paperless_billing VARCHAR(20),
    payment_method VARCHAR(50),
    monthly_charges DECIMAL(12,2),
    total_charges DECIMAL(12,2),
    updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id VARCHAR(100) NOT NULL,
    churn_probability DECIMAL(8,6) NOT NULL,
    risk_level VARCHAR(20) NOT NULL,
    recommendation TEXT,
    model_version VARCHAR(80) NOT NULL DEFAULT 'legacy',
    actual_churn TINYINT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_prediction_customer (customer_id),
    INDEX idx_prediction_created (created_at),
    INDEX idx_prediction_model (model_version)
);

CREATE TABLE IF NOT EXISTS retention_actions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    customer_id VARCHAR(100) NOT NULL,
    action VARCHAR(255) NOT NULL,
    notes TEXT,
    status VARCHAR(30) NOT NULL DEFAULT 'Planned',
    outcome VARCHAR(20) NOT NULL DEFAULT 'Pending',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS customer_snapshots (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    customer_id VARCHAR(100) NOT NULL,
    snapshot_month DATE NOT NULL,
    monthly_charges DECIMAL(12,2) NULL,
    churned TINYINT NULL,
    contract_type VARCHAR(40) NULL,
    tenure INT NULL,
    source VARCHAR(100) NOT NULL DEFAULT 'uploaded',
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE KEY uq_customer_snapshot_month (customer_id, snapshot_month),
    INDEX idx_snapshot_month (snapshot_month)
);

CREATE TABLE IF NOT EXISTS model_versions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    model_version VARCHAR(80) NOT NULL UNIQUE,
    metrics_json LONGTEXT NOT NULL,
    registered_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS model_evaluations (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    model_version VARCHAR(80) NOT NULL,
    labeled_predictions INT NOT NULL,
    metrics_json LONGTEXT NOT NULL,
    drift_json LONGTEXT NOT NULL,
    evaluated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_model_evaluation_version (model_version),
    INDEX idx_model_evaluation_date (evaluated_at)
);
