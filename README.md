# Customer Risk Analytics & Retention Management System

**ChurnGuard AI** is the product name for this resume project.

A customer-risk analytics and retention decision-support system built with Flask, XGBoost, scikit-learn, and MySQL.

## Highlights

- Responsive analytics dashboard with customer, prediction, and retention views
- Single-customer and batch CSV churn predictions with downloadable results
- Authenticated REST API and MySQL-backed prediction history
- Feature-impact explanations and actionable retention recommendations
- Reproducible XGBoost training and model evaluation pipeline

## Model evaluation

- XGBoost is the sole production model.
- Stratified 5-fold cross-validation with PR-AUC as the primary metric.
- Six controlled XGBoost configurations are tuned on the training data.
- Validation-set threshold optimization; the final test set remains untouched for benchmarking.
- Logistic Regression and majority-class baselines are compared on the same held-out test split.
- Class imbalance is handled with XGBoost `scale_pos_weight`.
- Production artifact is the complete preprocessing + XGBoost pipeline.
- Baselines are evaluation-only; XGBoost remains the selected production model.
- The held-out top-decile churn lift is 2.8857× on this split (76.6% observed churn in the top-ranked 10%, versus 26.54% overall).

### Held-out test results

Measured on the supplied 7,043-record dataset with a 1,409-record test split:

- Dataset: 7,043 records
- Test set: 1,409 records
- PR-AUC: 0.6625
- ROC-AUC: 0.8462
- Precision: 0.5860
- Recall: 0.6925
- F1: 0.6348
- Accuracy: 0.7885
- Optimized classification threshold: 0.62

| Model | PR-AUC | ROC-AUC | Threshold |
|---|---:|---:|---:|
| XGBoost (production) | 0.6625 | 0.8462 | 0.62 |
| Logistic Regression | 0.6533 | 0.8457 | 0.65 |
| Majority Class | 0.2654 | 0.5000 | 0.50 |

These metrics are specific to the supplied dataset and evaluation setup; they do not guarantee future customer outcomes.

## Run locally

Requires Python 3.13 or newer and a running MySQL server.

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` in the project root. Set a MySQL account, its password, a unique administrator username and password, and a random Flask secret key. Generate a key with:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the generated key into `APP_SECRET_KEY` in `.env`. Start MySQL separately and configure its host and credentials in `.env`. The MySQL account needs permission to create the configured database when `MYSQL_CREATE_DATABASE=true`.

The trained model artifacts are already in `models/`; retrain only when you intend to regenerate them. With MySQL running and `.env` configured, start the app:

```bash
python webapp.py
```

Open `http://127.0.0.1:8000`. The app can start if MySQL is unavailable, but database-backed features will not work until the database connection is configured.

## Database-backed deployment

For production, provision a MySQL database and an application account with permissions to create and alter tables (the app initializes and migrates its schema). Set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE`, `MYSQL_USER`, `MYSQL_PASSWORD`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and `APP_SECRET_KEY` in the deployment secret manager; set `MYSQL_CREATE_DATABASE=false` when the database is provisioned. Do not commit `.env` or paste real secrets into source files. For HTTPS deployments, set `SESSION_COOKIE_SECURE=true` and terminate TLS at a trusted reverse proxy/load balancer. The health endpoint is `GET /api/health`; a degraded response means the model loaded but MySQL is not reachable.

## Tests

Run the test suite with:

```bash
python -m pytest -q
```

## Analytics & visualizations

The dashboard combines the supplied one-time customer dataset with the separately persisted MySQL operational data:

- Churned vs retained customer distribution
- Tenure-based customer segments, monthly revenue, and a clearly labeled 12-month value proxy
- High-value customer identification using the supplied dataset's monthly-charge 75th percentile
- Saved-customer revenue at risk (monthly charges × latest churn probability) and ranked customer list
- Saved prediction risk distribution
- Contract type vs churn outcome
- Tenure band vs observed churn rate
- Monthly-charge groups vs observed churn rate
- Active service count vs observed churn rate
- Model metric visualization (Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC)
- Visual confusion matrix using the stored test-set counts
- Customer 360 financial and service charts
- Customer prediction-probability history from MySQL

Charts use lightweight in-app SVG JavaScript and do not depend on an external chart CDN. Metrics describe this dataset and evaluation setup; they do not guarantee future customer outcomes.

## Real historical snapshots

The public Telco dataset is a single snapshot. ChurnGuard does not generate historical rows from it. Import new, genuinely dated observations from **Historical Trends** using a CSV with these required columns:

```csv
CustomerID,SnapshotMonth,MonthlyCharges,Churn,ContractType,Tenure
C001,2025-01,65.00,No,Month-to-month,8
C001,2025-02,65.00,Yes,Month-to-month,9
```

The rows above illustrate the format only; they are not derived from the bundled dataset. `CustomerID` and `SnapshotMonth` are required; the other columns are optional. `SnapshotMonth` accepts `YYYY-MM` or a date. Re-importing the same customer-month updates that snapshot. Trends and comparisons use only imported records with known labels.

Historical snapshots also attach observed churn labels to predictions from that customer and month. This enables post-deployment evaluation by model version once actual outcomes have been collected.

## Retention and model monitoring

- Retention actions can be marked **Pending**, **Retained**, or **Churned**. Campaign success is reported only for resolved outcomes.
- Retention outcome rates are user-reported, and the estimated one-month charge proxy for marked-retained customers is not verified revenue saved, causal attribution, or a lifetime-value claim.
- Each prediction records the model version used. Model versions retain their evaluation report in MySQL.
- The Monitoring page compares live prediction/feature distributions with the bundled training reference using PSI. A PSI of 0.20 or more is a review signal, not an automatic retraining trigger; small samples are explicitly flagged.
- Monitoring metrics based on future behavior appear only after real dated snapshots provide labels.
- Run `python monitor_model.py` to store a dated monitoring evaluation. On Windows, `.\install_monitoring_task.ps1 -Time "08:00"` registers a daily Task Scheduler job (24-hour local time; runs while the current user is logged in). On macOS/Linux, schedule `python monitor_model.py` with cron. The command exits with an error if the database or monitoring query is unavailable.

Model retraining validates required columns, label values, customer IDs, numeric fields, and domain ranges. The model report includes a held-out top-decile churn lift measure. No automated retraining or intervention is triggered by these indicators.

## Resume and interview demo

Suggested project title: **Customer Risk Analytics & Retention Management System**. Explain that ChurnGuard is the product name, XGBoost produces customer-level risk scores, and the dashboard is the primary business decision-support experience.

For a local demo:

1. Configure `.env` and confirm `GET /api/health` reports `status: ok`.
2. Show the held-out model comparison in **Model Lab**, noting that its results are specific to the supplied one-time dataset.
3. Score a customer and show the probability-weighted monthly revenue-at-risk estimate. Clarify that it is not realized loss.
4. Record a retention action, then update its outcome. Explain that the outcome rate is user-reported and the charge proxy is not causal or verified revenue saved.
5. Show **Historical Trends** empty until real dated observations are imported; do not present example CSV rows as actual results.
6. Show **Monitoring** and explain that labeled performance and drift checks require accumulated production predictions and real outcome labels.

Current validation covers the automated pytest suite and the local database used during development. A production deployment, external database reachability, and real customer-history import must be verified in the target environment with authorized credentials and source data.
