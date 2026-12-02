# Customer Risk Analytics & Retention Management System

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

Paste the generated key into `APP_SECRET_KEY` in `.env`. Start MySQL separately and configure its host and credentials in `.env`. The MySQL account needs permission to create the configured database when `MYSQL_CREATE_DATABASE=true`. Set `CURRENCY_SYMBOL` to match the units in your customer data; it changes display only and does not convert values. The bundled Telco dataset uses US-dollar amounts, so `$` is the default.

The trained model artifacts are already in `models/`; retrain only when you intend to regenerate them. With MySQL running and `.env` configured, start the app:

```bash
python webapp.py
```

Open `http://127.0.0.1:8000`. The app can start if MySQL is unavailable, but database-backed features will not work until the database connection is configured.

For a Linux pilot deployment, use a production WSGI server rather than Flask's development server:

```bash
gunicorn --bind 0.0.0.0:8000 --workers 2 --threads 4 --timeout 120 webapp:app
```

For production, set `APP_ENV=production`, `SESSION_COOKIE_SECURE=true`, `AUTO_INIT_DATABASE=false`, and `RATELIMIT_STORAGE_URI` to a shared Redis service. The `memory://` rate-limit store is for local development only and is not shared across Gunicorn workers. Put the service behind HTTPS and use deployment-managed secrets. If a trusted reverse proxy sits in front, set `PROXY_FIX_X_FOR` to its exact trusted proxy count; do not trust forwarded headers from arbitrary clients. Confirm worker and thread counts against the target host's CPU and memory limits.

## Database-backed deployment

For local development, `AUTO_INIT_DATABASE=true` lets the application initialize its schema. For production, provision the database, then run `python -m app.db` once with a migration account that can create and alter the required tables. Run the application with `AUTO_INIT_DATABASE=false` and a separate runtime account limited to the data operations it needs; app workers will not run schema DDL. Keep `MYSQL_CREATE_DATABASE=false` when the database is provisioned.

Set `MYSQL_HOST`, `MYSQL_PORT`, `MYSQL_DATABASE`, `MYSQL_USER`, `MYSQL_PASSWORD`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and `APP_SECRET_KEY` using deployment-managed secrets. Do not commit `.env` or paste real secrets into source files. The health endpoint is `GET /api/health`; it reports a generic database state without returning connection details.

### Authentication and API requests

HTML forms use CSRF tokens automatically. API clients must first request `GET /api/csrf-token`, retain the session cookie, and send the returned value in the `X-CSRF-Token` header on `POST` requests. `POST /api/login` returns a replacement token after authenticating; use that token for subsequent authenticated mutations. Login endpoints are limited to five attempts per minute per client address. Production must use a shared rate-limit backend such as Redis; configure the trusted proxy count correctly when requests pass through a reverse proxy.

## Tests

Run the test suite with:

```bash
python -m pytest -q
```

## Analytics & visualizations

The dashboard is an operational view of saved MySQL predictions:

- One risk distribution for stored prediction records
- A customer follow-up queue ranked by latest churn probability
- Recent saved predictions

Bundled sample-data analysis is kept out of the client dashboard. The dashboard does not show revenue-at-risk estimates because currency and financial assumptions must be confirmed for each client.

Other analytical views remain in their dedicated sections:

- Model Lab comparison, top-decile lift, and held-out confusion matrix
- Customer profile, prediction history, retention outcomes, and dated historical trends

Charts use lightweight in-app SVG JavaScript and do not depend on an external chart CDN. Model Lab metrics describe the current dataset and evaluation setup; they do not guarantee future customer outcomes.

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

Current automated tests do not replace a pilot rehearsal with the client's MySQL service, authorized data, identity/access expectations, and backup/recovery process. The bundled model metrics are sample-data results only; validate or retrain the model on representative, authorized client data before using its scores for operational decisions.
