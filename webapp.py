from __future__ import annotations

from pathlib import Path
import math
import os
import io
from functools import wraps

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for, abort, send_file

from app.ml import load_assets, predict_customer
from app import db
from app.security import verify_password

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")

DATA_PATH = BASE / "data" / "customer_churn.csv"
HIGH_THRESHOLD = float(os.getenv("HIGH_RISK_THRESHOLD", "0.70"))
MEDIUM_THRESHOLD = float(os.getenv("MEDIUM_RISK_THRESHOLD", "0.45"))

try:
    DF, MODEL, METRICS = load_assets()
    MODEL_ERROR = None
except Exception as exc:
    DF, MODEL, METRICS = pd.DataFrame(), None, {}
    MODEL_ERROR = str(exc)


def create_app() -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    secret_key = os.getenv("APP_SECRET_KEY", "").strip()
    if len(secret_key) < 32:
        raise RuntimeError("Set APP_SECRET_KEY to a random value of at least 32 characters in .env.")
    app.config.update(
        SECRET_KEY=secret_key,
        MAX_CONTENT_LENGTH=16 * 1024 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "false").strip().lower() in {"1", "true", "yes"},
        JSON_SORT_KEYS=False,
    )

    # Initialize the local MySQL schema if MySQL is available. A database failure
    # must not prevent the UI from opening; the status banner explains the issue.
    try:
        db.ensure_database()
        if METRICS.get("model_version"):
            db.register_model_version(METRICS["model_version"], METRICS)
        app.config["DB_STARTUP_ERROR"] = None
    except Exception as exc:
        app.config["DB_STARTUP_ERROR"] = str(exc)

    register_routes(app)
    return app


def risk_level(probability: float) -> str:
    if probability >= HIGH_THRESHOLD:
        return "HIGH"
    if probability >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def recommendation(row: dict, probability: float) -> list[str]:
    actions: list[str] = []
    if probability >= HIGH_THRESHOLD:
        actions.append("Prioritize a retention review and contact the customer.")
    elif probability >= MEDIUM_THRESHOLD:
        actions.append("Monitor the customer and review possible service or plan concerns.")
    else:
        actions.append("Continue normal engagement and monitor future risk changes.")

    if str(row.get("ContractType", "")) == "Month-to-month":
        actions.append("Review whether a suitable longer-term plan or loyalty benefit is appropriate.")
    if float(row.get("Tenure", 0) or 0) <= 6:
        actions.append("Consider an onboarding check-in for early customer friction.")
    if "MonthlyCharges" in DF and float(row.get("MonthlyCharges", 0) or 0) >= float(DF["MonthlyCharges"].median()):
        actions.append("Review price/value fit and available service options.")
    if str(row.get("TechSupport", "")) == "No":
        actions.append("Check whether technical support could address the customer's needs.")
    return actions


FORM_NUMERIC_DEFAULTS = {
    "SeniorCitizen": 0,
    "Tenure": 0,
    "MonthlyCharges": 70.0,
    "TotalCharges": 0.0,
}

def fields_for_form(values=None, new_customer=False):
    values = values or {}
    fields = []
    if DF.empty:
        return fields
    for col in DF.columns:
        if col in ("CustomerID", "Churn"):
            continue
        if pd.api.types.is_numeric_dtype(DF[col]):
            median = DF[col].median()
            default = FORM_NUMERIC_DEFAULTS.get(col, 0 if pd.isna(median) else float(median)) if new_customer else values.get(col, 0 if pd.isna(median) else float(median))
            fields.append({"name": col, "type": "number", "value": default})
        else:
            options = sorted(DF[col].dropna().astype(str).unique().tolist())
            default = values.get(col, options[0] if options else "")
            fields.append({"name": col, "type": "select", "options": options, "value": str(default)})
    return fields


def parse_customer(source):
    customer = {}
    errors = []
    for field in fields_for_form():
        raw = source.get(field["name"], "")
        if field["type"] == "number":
            try:
                value = float(raw)
                if not math.isfinite(value):
                    raise ValueError
                if field["name"] in ("Tenure", "SeniorCitizen"):
                    if not value.is_integer():
                        raise ValueError
                    value = int(value)
                customer[field["name"]] = value
            except Exception:
                errors.append(f"{field['name']} must be a valid whole number." if field["name"] in ("Tenure", "SeniorCitizen") else f"{field['name']} must be a valid number.")
        else:
            value = str(raw).strip()
            if value not in field["options"]:
                errors.append(f"{field['name']} has an invalid value.")
            customer[field["name"]] = value
    # Domain validation prevents impossible values from reaching the model.
    if "SeniorCitizen" in customer and customer["SeniorCitizen"] not in (0, 1):
        errors.append("SeniorCitizen must be 0 or 1.")
    if "Tenure" in customer and not 0 <= customer["Tenure"] <= 100:
        errors.append("Tenure must be between 0 and 100 months.")
    if "MonthlyCharges" in customer and customer["MonthlyCharges"] < 0:
        errors.append("MonthlyCharges cannot be negative.")
    if "TotalCharges" in customer and customer["TotalCharges"] < 0:
        errors.append("TotalCharges cannot be negative.")
    return customer, errors


def logged_in() -> bool:
    return bool(session.get("user"))


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not logged_in():
            return redirect(url_for("login_page"))
        return view(*args, **kwargs)
    return wrapped


def api_login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not logged_in():
            return jsonify({"error": "Authentication required."}), 401
        return view(*args, **kwargs)
    return wrapped


def parse_api_limit(raw_value: str | None, default: int = 50) -> int:
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError:
        raise ValueError("limit must be an integer.") from None
    return min(max(value, 1), 100)


def validate_retention_action(customer_id, action, notes="", status="Planned"):
    values = {
        "customer_id": customer_id,
        "action": action,
        "notes": notes,
        "status": status,
    }
    errors = []
    for name, value in values.items():
        if not isinstance(value, str):
            errors.append(f"{name} must be a string.")
            continue
        values[name] = value.strip()

    limits = {"customer_id": 100, "action": 255, "status": 30}
    for name, limit in limits.items():
        value = values[name]
        if not value:
            errors.append(f"{name} is required.")
        elif len(value) > limit:
            errors.append(f"{name} must be {limit} characters or fewer.")
    if len(values["notes"].encode("utf-8")) > 65535:
        errors.append("notes must be 65,535 bytes or fewer.")
    return values, errors


def base_context(**kwargs):
    status = db.db_status()
    return {
        "user": session.get("user"),
        "db_status": status,
        "model_loaded": MODEL is not None,
        "model_error": MODEL_ERROR,
        "model_version": METRICS.get("model_version", "3.0-XGBoost"),
        "metrics_prediction_threshold": METRICS.get("prediction_threshold", 0.50),
        **kwargs,
    }


def explanation(customer: dict, base_probability: float):
    if MODEL is None or DF.empty:
        return []
    raw_cols = [c for c in DF.columns if c not in ("CustomerID", "Churn")]
    base = pd.DataFrame([customer])
    results = []
    for col in raw_cols:
        altered = base.copy()
        if pd.api.types.is_numeric_dtype(DF[col]):
            altered[col] = DF[col].median()
        else:
            mode = DF[col].dropna().mode()
            if not mode.empty:
                altered[col] = mode.iloc[0]
        try:
            from app.ml import prepare_features
            probability = float(MODEL.predict_proba(prepare_features(altered))[:, 1][0])
            results.append({"feature": col, "impact": round(float(base_probability - probability), 4)})
        except Exception:
            continue
    results.sort(key=lambda x: abs(x["impact"]), reverse=True)
    return results[:6]


def customer_db_payload(customer_id: str, values: dict) -> dict:
    mapping = {
        "Gender": "gender", "SeniorCitizen": "senior_citizen", "Partner": "partner",
        "Dependents": "dependents", "Tenure": "tenure", "PhoneService": "phone_service",
        "MultipleLines": "multiple_lines", "ServiceType": "service_type",
        "OnlineSecurity": "online_security", "OnlineBackup": "online_backup",
        "DeviceProtection": "device_protection", "TechSupport": "tech_support",
        "StreamingTV": "streaming_tv", "StreamingMovies": "streaming_movies",
        "ContractType": "contract_type", "PaperlessBilling": "paperless_billing",
        "PaymentMethod": "payment_method", "MonthlyCharges": "monthly_charges",
        "TotalCharges": "total_charges",
    }
    return {"customer_id": customer_id, **{db_col: values.get(csv_col) for csv_col, db_col in mapping.items()}}


def predict_and_store(customer_id: str, values: dict) -> dict:
    if MODEL is None:
        raise RuntimeError(f"Model unavailable: {MODEL_ERROR}")
    probability = predict_customer(MODEL, values)
    risk = risk_level(probability)
    actions = recommendation(values, probability)
    rec = " ".join(actions)
    db.save_customer(customer_db_payload(customer_id, values))
    prediction_id = db.save_prediction(
        customer_id, probability, risk, rec,
        METRICS.get("model_version", "unknown"),
    )
    return {
        "prediction_id": prediction_id,
        "customer_id": customer_id,
        "churn_probability": round(probability, 4),
        "churn_probability_percent": round(probability * 100, 2),
        "risk_level": risk,
        "recommendations": actions,
        "explanation": explanation(values, probability),
    }


def analytics_payload():
    """Build analytics from real dataset outcomes plus persisted prediction counts."""
    empty = {
        "dataset_total": 0, "churned": 0, "retained": 0, "churned_percent": 0,
        "churn": [], "prediction_risk": [], "contract": [], "tenure": [],
        "charges": [], "services": [], "segments": [], "monthly_revenue": 0,
        "estimated_12m_value": 0, "high_value_customers": 0,
        "high_value_monthly_charge_cutoff": 0, "high_value_rows": [],
    }
    if DF.empty:
        return empty

    frame = DF.copy()
    outcome = frame["Churn"].astype(str).str.strip().str.lower().map(
        {"yes": 1, "no": 0, "true": 1, "false": 0, "1": 1, "0": 0}
    ) if "Churn" in frame else pd.Series(dtype="float64")

    churned = int((outcome == 1).sum())
    retained = int((outcome == 0).sum())
    total = int(len(frame))
    churn = [
        {"label": "Churned", "value": churned},
        {"label": "Retained", "value": retained},
    ]

    prediction_risk = []
    try:
        prediction_stats = db.prediction_stats() or {}
        prediction_risk = [
            {"label": "High", "value": int(prediction_stats.get("high_risk") or 0)},
            {"label": "Medium", "value": int(prediction_stats.get("medium_risk") or 0)},
            {"label": "Low", "value": int(prediction_stats.get("low_risk") or 0)},
        ]
    except Exception:
        # Dashboard remains useful when MySQL is unavailable; no fake prediction data is shown.
        prediction_risk = []

    contract = []
    if "ContractType" in frame and "Churn" in frame:
        work = frame.assign(_y=outcome)
        for name, group in work.groupby("ContractType", dropna=False):
            contract.append({
                "label": str(name),
                "churned": int((group["_y"] == 1).sum()),
                "retained": int((group["_y"] == 0).sum()),
            })

    tenure = []
    if "Tenure" in frame and "Churn" in frame:
        bins = [-1, 6, 12, 24, 36, 48, 60, 120]
        labels = ["0–6", "7–12", "13–24", "25–36", "37–48", "49–60", "61+"]
        work = frame.assign(
            _y=outcome,
            _tenure_bucket=pd.cut(pd.to_numeric(frame["Tenure"], errors="coerce"), bins=bins, labels=labels),
        )
        for label, group in work.groupby("_tenure_bucket", observed=False):
            if len(group):
                tenure.append({
                    "label": str(label),
                    "churn_rate": round(float(group["_y"].mean() * 100), 2),
                    "customers": int(len(group)),
                })

    charges = []
    if "MonthlyCharges" in frame and "Churn" in frame:
        numeric = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
        work = frame.assign(_y=outcome, _charge_bucket=pd.qcut(numeric, q=5, duplicates="drop"))
        for index, (label, group) in enumerate(work.groupby("_charge_bucket", observed=False), start=1):
            if len(group):
                charges.append({
                    "label": f"Group {index}",
                    "churn_rate": round(float(group["_y"].mean() * 100), 2),
                    "customers": int(len(group)),
                    "range": str(label),
                })

    services = []
    service_cols = [c for c in [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ] if c in frame]
    if service_cols and "Churn" in frame:
        active = frame[service_cols].astype(str).apply(lambda col: col.str.strip().str.lower().eq("yes")).sum(axis=1)
        work = frame.assign(_y=outcome, _active=active)
        for count, group in work.groupby("_active"):
            if len(group):
                services.append({
                    "label": str(int(count)),
                    "churn_rate": round(float(group["_y"].mean() * 100), 2),
                    "customers": int(len(group)),
                })

    tenure_values = pd.to_numeric(frame.get("Tenure"), errors="coerce")
    tenure_group = pd.cut(
        tenure_values, bins=[-1, 12, 36, float("inf")],
        labels=["New (0–12 months)", "Growing (13–36 months)", "Established (37+ months)"],
    )
    segments = []
    for label, group in frame.assign(_y=outcome, _segment=tenure_group).groupby("_segment", observed=True):
        charges_value = pd.to_numeric(group.get("MonthlyCharges"), errors="coerce")
        total_value = pd.to_numeric(group.get("TotalCharges"), errors="coerce")
        segments.append({
            "label": str(label),
            "customers": int(len(group)),
            "churn_rate": round(float(group["_y"].mean() * 100), 2),
            "monthly_revenue": round(float(charges_value.fillna(0).sum()), 2),
            "estimated_12m_value": round(float((total_value.fillna(0) + charges_value.fillna(0) * 12).sum()), 2),
        })

    monthly_revenue = pd.to_numeric(frame.get("MonthlyCharges"), errors="coerce")
    high_value_cutoff = float(monthly_revenue.quantile(0.75))
    high_value_count = int((monthly_revenue >= high_value_cutoff).sum())
    high_value_rows = []
    if "CustomerID" in frame:
        high_value_frame = frame.assign(_monthly_revenue=monthly_revenue).nlargest(
            10, "_monthly_revenue"
        )
        high_value_rows = [{
            "customer_id": str(row["CustomerID"]),
            "monthly_charges": round(float(row["_monthly_revenue"]), 2),
            "tenure": int(row["Tenure"]) if pd.notna(row.get("Tenure")) else None,
            "contract": str(row.get("ContractType", "")),
        } for _, row in high_value_frame.iterrows()]
    return {
        "dataset_total": total,
        "churned": churned,
        "retained": retained,
        "churned_percent": round((churned / total) * 100, 2) if total else 0,
        "churn": churn,
        "prediction_risk": prediction_risk,
        "contract": contract,
        "tenure": tenure,
        "charges": charges,
        "services": services,
        "segments": segments,
        "monthly_revenue": round(float(monthly_revenue.fillna(0).sum()), 2),
        "estimated_12m_value": round(float((
            pd.to_numeric(frame.get("TotalCharges"), errors="coerce").fillna(0)
            + monthly_revenue.fillna(0) * 12
        ).sum()), 2),
        "high_value_customers": high_value_count,
        "high_value_monthly_charge_cutoff": round(high_value_cutoff, 2),
        "high_value_rows": high_value_rows,
    }


def parse_snapshot_csv(upload):
    if upload is None or not upload.filename:
        raise ValueError("Choose a dated customer snapshot CSV to import.")
    if not upload.filename.lower().endswith(".csv"):
        raise ValueError("Snapshot upload must be a CSV file.")
    try:
        frame = pd.read_csv(upload, dtype={"CustomerID": "string"})
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ValueError(f"Could not read snapshot CSV: {exc}") from exc
    frame.columns = [str(column).strip() for column in frame.columns]
    required = {"CustomerID", "SnapshotMonth"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
    if frame.empty:
        raise ValueError("Snapshot CSV contains no rows.")
    if len(frame) > 100000:
        raise ValueError("Snapshot CSV exceeds the 100,000 row import limit.")

    allowed = {"CustomerID", "SnapshotMonth", "MonthlyCharges", "Churn", "ContractType", "Tenure"}
    unexpected = set(frame.columns) - allowed
    if unexpected:
        raise ValueError("Unsupported snapshot columns: " + ", ".join(sorted(unexpected)))
    frame["CustomerID"] = frame["CustomerID"].fillna("").astype(str).str.strip()
    if frame["CustomerID"].eq("").any():
        raise ValueError("Every snapshot row must include a CustomerID.")
    if frame["CustomerID"].str.len().gt(100).any():
        raise ValueError("CustomerID values must be 100 characters or fewer.")

    months = pd.to_datetime(frame["SnapshotMonth"], errors="coerce")
    if months.isna().any():
        raise ValueError("SnapshotMonth values must be valid dates or YYYY-MM months.")
    frame["SnapshotMonth"] = months.dt.strftime("%Y-%m-01")
    if frame.duplicated(["CustomerID", "SnapshotMonth"]).any():
        raise ValueError("A customer may appear only once per snapshot month in an upload.")

    if "MonthlyCharges" in frame:
        charges = pd.to_numeric(frame["MonthlyCharges"], errors="coerce")
        invalid = frame["MonthlyCharges"].notna() & charges.isna()
        if invalid.any() or not np.isfinite(charges.dropna()).all() or (charges.dropna() < 0).any():
            raise ValueError("MonthlyCharges must be finite, non-negative numeric values.")
        frame["MonthlyCharges"] = charges
    else:
        frame["MonthlyCharges"] = None

    if "Tenure" in frame:
        tenure = pd.to_numeric(frame["Tenure"], errors="coerce")
        invalid = frame["Tenure"].notna() & tenure.isna()
        valid_tenure = tenure.dropna()
        if (
            invalid.any()
            or not np.isfinite(valid_tenure).all()
            or (valid_tenure < 0).any()
            or (valid_tenure > 100).any()
            or not np.equal(valid_tenure, np.floor(valid_tenure)).all()
        ):
            raise ValueError("Tenure must be a whole number of months between 0 and 100.")
        frame["Tenure"] = tenure
    else:
        frame["Tenure"] = None

    if "Churn" in frame:
        labels = frame["Churn"].fillna("").astype(str).str.strip().str.lower()
        label_map = {"yes": 1, "true": 1, "1": 1, "no": 0, "false": 0, "0": 0, "": None}
        invalid = ~labels.isin(label_map)
        if invalid.any():
            raise ValueError("Churn values must be Yes, No, 1, 0, or blank.")
        frame["Churn"] = labels.map(label_map)
    else:
        frame["Churn"] = None
    contract = frame["ContractType"] if "ContractType" in frame else pd.Series(
        [None] * len(frame), index=frame.index, dtype=object
    )
    frame["ContractType"] = contract.astype(object).where(contract.notna(), None)
    if frame["ContractType"].map(lambda value: len(str(value)) if value is not None else 0).gt(40).any():
        raise ValueError("ContractType values must be 40 characters or fewer.")
    return [{
        "customer_id": row.CustomerID,
        "snapshot_month": row.SnapshotMonth,
        "monthly_charges": None if pd.isna(row.MonthlyCharges) else float(row.MonthlyCharges),
        "churned": None if pd.isna(row.Churn) else int(row.Churn),
        "contract_type": row.ContractType,
        "tenure": None if pd.isna(row.Tenure) else int(row.Tenure),
    } for row in frame.itertuples(index=False)]


def model_monitoring_payload():
    payload = {
        "current_model_version": METRICS.get("model_version", "unknown"),
        "versions": [],
        "labeled_predictions": 0,
        "performance": None,
        "performance_by_version": [],
        "evaluation_history": [],
        "drift": [],
    }
    try:
        payload["versions"] = db.model_version_history()
        labeled = db.labeled_predictions()
        payload["labeled_predictions"] = len(labeled)
        if labeled:
            from sklearn.metrics import average_precision_score, roc_auc_score
            reports = {
                row["model_version"]: row["metrics"]
                for row in payload["versions"]
            }
            reports.setdefault(payload["current_model_version"], METRICS)
            grouped = {}
            for row in labeled:
                grouped.setdefault(row["model_version"], []).append(row)
            for version, rows in grouped.items():
                labels = np.asarray([int(row["actual_churn"]) for row in rows])
                probabilities = np.asarray([float(row["churn_probability"]) for row in rows])
                version_report = reports.get(version, {})
                version_threshold = version_report.get("results", {}).get(
                    version_report.get("best_model", "XGBoost"), {}
                ).get("Threshold", version_report.get("prediction_threshold", 0.5))
                predicted = probabilities >= float(version_threshold)
                true_positive = int(((predicted) & (labels == 1)).sum())
                metrics = {
                    "model_version": version,
                    "labeled_customers": len(rows),
                    "threshold": float(version_threshold),
                    "accuracy": round(float((predicted.astype(int) == labels).mean()), 4),
                    "precision": round(true_positive / max(int(predicted.sum()), 1), 4),
                    "recall": round(true_positive / max(int((labels == 1).sum()), 1), 4),
                }
                if len(np.unique(labels)) == 2:
                    metrics["roc_auc"] = round(float(roc_auc_score(labels, probabilities)), 4)
                    metrics["pr_auc"] = round(float(average_precision_score(labels, probabilities)), 4)
                payload["performance_by_version"].append(metrics)
            payload["performance"] = next((
                item for item in payload["performance_by_version"]
                if item["model_version"] == payload["current_model_version"]
            ), payload["performance_by_version"][0])
        live = db.recent_predictions(5000)
        reference = METRICS.get("score_distribution_reference", [])
        if live and reference:
            edges = np.linspace(0, 1, 11)
            observed = np.histogram(
                [float(row["churn_probability"]) for row in live], bins=edges
            )[0]
            expected = np.asarray(reference, dtype=float)
            if expected.sum() and observed.sum():
                expected = expected / expected.sum()
                observed = observed / observed.sum()
                expected = np.clip(expected, 1e-6, None)
                observed = np.clip(observed, 1e-6, None)
                score_psi = float(np.sum((observed - expected) * np.log(observed / expected)))
                sample_size = len(live)
                payload["drift"].append({
                    "feature": "Prediction score",
                    "psi": round(score_psi, 4) if sample_size >= 30 else None,
                    "sample_size": sample_size,
                    "status": "Insufficient sample" if sample_size < 30 else (
                        "Potential drift" if score_psi >= 0.20 else "Within reference range"
                    ),
                })
        customers = db.list_customers(limit=5000)
        for field in ("tenure", "monthly_charges"):
            reference_values = pd.to_numeric(
                DF["Tenure" if field == "tenure" else "MonthlyCharges"], errors="coerce"
            ).dropna().to_numpy()
            observed_values = pd.to_numeric(
                pd.Series([row.get(field) for row in customers]), errors="coerce"
            ).dropna().to_numpy()
            if len(reference_values) and len(observed_values):
                edges = np.unique(np.quantile(reference_values, np.linspace(0, 1, 11)))
                if len(edges) > 2:
                    edges[0], edges[-1] = -np.inf, np.inf
                    expected = np.histogram(reference_values, bins=edges)[0].astype(float)
                    observed = np.histogram(observed_values, bins=edges)[0].astype(float)
                    expected = np.clip(expected / expected.sum(), 1e-6, None)
                    observed = np.clip(observed / observed.sum(), 1e-6, None)
                    psi = float(np.sum((observed - expected) * np.log(observed / expected)))
                    sample_size = len(observed_values)
                    payload["drift"].append({
                        "feature": "Tenure" if field == "tenure" else "Monthly charges",
                        "psi": round(psi, 4) if sample_size >= 30 else None,
                        "sample_size": sample_size,
                        "status": "Insufficient sample" if sample_size < 30 else (
                            "Potential drift" if psi >= 0.20 else "Within reference range"
                        ),
                    })
        payload["evaluation_history"] = db.monitoring_evaluation_history()
    except Exception as exc:
        payload["error"] = str(exc)
    return payload

def register_routes(app: Flask):
    # ------------------------- UI -------------------------
    @app.get("/login")
    def login_page():
        if logged_in():
            return redirect(url_for("dashboard"))
        return render_template("login.html", **base_context(error=None))

    @app.post("/login")
    def login():
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        try:
            status = db.db_status()
            if not status.get("ok"):
                db.ensure_database()
            user = db.authenticate(username, password, verify_password)
        except Exception as exc:
            return render_template("login.html", **base_context(error=f"Database connection failed: {exc}")), 500
        if not user:
            return render_template("login.html", **base_context(error="Invalid username or password.")), 401
        session.clear()
        session["user"] = {"id": user["id"], "username": user["username"], "role": user["role"]}
        return redirect(url_for("dashboard"))

    @app.get("/logout")
    def logout():
        session.clear()
        return redirect(url_for("login_page"))

    @app.get("/")
    @login_required
    def dashboard():
        stats = {"total": 0, "high_risk": 0, "medium_risk": 0, "low_risk": 0, "avg_probability": 0}
        rows, ranked_customers, revenue, error = [], [], {}, None
        try:
            stats = db.prediction_stats() or stats
            rows = db.recent_predictions(8)
            revenue = db.revenue_at_risk() or {}
            ranked_customers = db.saved_customer_risk(10)
        except Exception as exc:
            error = str(exc)
        return render_template(
            "dashboard.html",
            **base_context(
                heading="Dashboard",
                stats={
                    "total": int(stats.get("total") or 0),
                    "high": int(stats.get("high_risk") or 0),
                    "medium": int(stats.get("medium_risk") or 0),
                    "low": int(stats.get("low_risk") or 0),
                    "avg": round(float(stats.get("avg_probability") or 0) * 100, 1),
                    "monthly_at_risk": round(float(revenue.get("monthly_revenue_at_risk") or 0), 2),
                    "scored_customers": int(revenue.get("scored_customers") or 0),
                },
                rows=rows,
                ranked_customers=ranked_customers,
                analytics=analytics_payload(),
                error=error,
                model=METRICS.get("best_model", "Unknown"),
                metrics_selection=METRICS.get("selection_metric", "Cross-validation"),
            ),
        )

    @app.get("/predict")
    @login_required
    def predict_page():
        selected_id = request.args.get("customer_id", "").strip()
        mode = request.args.get("mode", "new").strip().lower()
        if mode not in {"new", "existing"}:
            mode = "new"
        values = {}
        if mode == "existing" and selected_id and "CustomerID" in DF:
            match = DF[DF["CustomerID"].astype(str).eq(selected_id)]
            if not match.empty:
                values = match.iloc[0].drop(labels=["CustomerID", "Churn"], errors="ignore").to_dict()
        return render_template("predict.html", **base_context(
            heading="Predict Customer",
            fields=fields_for_form(values, new_customer=(mode == "new")),
            error=None, selected_customer_id=selected_id, mode=mode,
        ))

    @app.post("/predict")
    @login_required
    def predict_form():
        customer_id = request.form.get("customer_id", "").strip()
        mode = request.form.get("mode", "new").strip().lower()
        if mode not in {"new", "existing"}:
            mode = "new"
        if not customer_id:
            return render_template("predict.html", **base_context(
                heading="Predict Customer", fields=fields_for_form(new_customer=(mode == "new")),
                error="Customer ID is required.", selected_customer_id="", mode=mode
            )), 400
        customer, errors = parse_customer(request.form)
        if errors:
            return render_template("predict.html", **base_context(
                heading="Predict Customer", fields=fields_for_form(customer, new_customer=(mode == "new")),
                error=" ".join(errors), selected_customer_id=customer_id, mode=mode
            )), 422
        try:
            result = predict_and_store(customer_id, customer)
            result["customer_type"] = "New customer" if mode == "new" else "Existing customer"
            return render_template("predict_result.html", **base_context(heading="Prediction Result", result=result))
        except Exception as exc:
            return render_template("predict.html", **base_context(
                heading="Predict Customer", fields=fields_for_form(customer, new_customer=(mode == "new")),
                error=f"Prediction failed: {exc}", selected_customer_id=customer_id, mode=mode
            )), 500

    @app.get("/predict-result")
    @login_required
    def predict_result_page():
        return render_template("predict_result.html", **base_context(heading="Prediction Result", result=None))

    @app.get("/batch-predict")
    @login_required
    def batch_predict_page():
        return render_template("batch_predict.html", **base_context(heading="Batch Prediction", error=None, result=None))

    @app.post("/batch-predict")
    @login_required
    def batch_predict():
        upload = request.files.get("file")
        if not upload or not upload.filename.lower().endswith(".csv"):
            return render_template("batch_predict.html", **base_context(heading="Batch Prediction", error="Please upload a CSV file.", result=None)), 400
        try:
            raw = upload.read()
            if len(raw) > 5 * 1024 * 1024:
                raise ValueError("CSV file must be 5 MB or smaller.")
            batch = pd.read_csv(io.BytesIO(raw))
            if "CustomerID" not in batch.columns:
                raise ValueError("CSV must contain a CustomerID column.")
            output = []
            errors = []
            for idx, row in batch.iterrows():
                customer_id = str(row.get("CustomerID", "")).strip()
                values = {k: row[k] for k in batch.columns if k not in {"CustomerID", "Churn"}}
                valid, validation_errors = parse_customer(values)
                if not customer_id or validation_errors:
                    errors.append({"row": int(idx) + 2, "customer_id": customer_id or "(missing)", "error": "; ".join(validation_errors) or "CustomerID is required."})
                    continue
                result = predict_and_store(customer_id, valid)
                output.append({
                    "CustomerID": customer_id,
                    "ChurnProbability": result["churn_probability_percent"],
                    "RiskLevel": result["risk_level"],
                    "Recommendation": " ".join(result["recommendations"]),
                })
            result = {"processed": len(output), "errors": errors, "rows": output}
            return render_template("batch_predict.html", **base_context(heading="Batch Prediction", error=None, result=result))
        except Exception as exc:
            return render_template("batch_predict.html", **base_context(heading="Batch Prediction", error=f"Batch prediction failed: {exc}", result=None)), 500

    @app.post("/batch-predict/download")
    @login_required
    def batch_predict_download():
        payload = request.form.get("rows", "")
        if not payload:
            return redirect(url_for("batch_predict_page"))
        import json as _json
        rows = _json.loads(payload)
        frame = pd.DataFrame(rows)
        stream = io.BytesIO()
        frame.to_csv(stream, index=False)
        stream.seek(0)
        return send_file(stream, mimetype="text/csv", as_attachment=True, download_name="churnguard_batch_predictions.csv")

    @app.get("/history")
    @login_required
    def history():
        q = request.args.get("q", "")
        risk = request.args.get("risk", "")
        try:
            rows = db.search_predictions(q.strip(), risk.strip())
            error = None
        except Exception as exc:
            rows, error = [], str(exc)
        history_chart = [{"label": str(i+1), "risk": round(float(r.get('churn_probability') or 0) * 100, 2)} for i, r in enumerate(reversed(rows[:20]))]
        return render_template("history.html", **base_context(heading="Prediction History", rows=rows, q=q, risk=risk, error=error, history_chart=history_chart))

    @app.get("/retention")
    @login_required
    def retention():
        try:
            actions, error = db.recent_actions(), None
        except Exception as exc:
            actions, error = [], str(exc)
        status_counts = {}
        for action in actions:
            key = str(action.get('status') or 'Planned')
            status_counts[key] = status_counts.get(key, 0) + 1
        retention_chart = [{"label": k, "value": v} for k, v in sorted(status_counts.items())]
        try:
            campaign_metrics = db.retention_performance()
        except Exception as exc:
            campaign_metrics = []
            error = error or str(exc)
        measured = sum(int(item.get("measured") or 0) for item in campaign_metrics)
        retained = sum(int(item.get("retained") or 0) for item in campaign_metrics)
        try:
            charge_proxy = db.retention_estimated_charge_proxy()
        except Exception as exc:
            charge_proxy = 0
            error = error or str(exc)
        return render_template("retention.html", **base_context(
            heading="Retention Actions", actions=actions, error=error,
            retention_chart=retention_chart, campaign_metrics=campaign_metrics,
            outcome_rate=round(retained / measured * 100, 1) if measured else None,
            estimated_charge_proxy=round(charge_proxy, 2),
        ))

    @app.post("/retention")
    @login_required
    def retention_action():
        values, errors = validate_retention_action(
            request.form.get("customer_id", ""),
            request.form.get("action", ""),
            request.form.get("notes", ""),
        )
        if errors:
            abort(400, description=" ".join(errors))
        error = None
        try:
            db.save_retention_action(
                values["customer_id"],
                values["action"],
                values["notes"],
                values["status"],
            )
        except Exception as exc:
            error = str(exc)
        if error:
            return render_template("retention.html", **base_context(
                heading="Retention Actions", actions=[], error=error,
                retention_chart=[], campaign_metrics=[], outcome_rate=None,
                estimated_charge_proxy=0,
            )), 503
        return redirect(url_for("retention"))

    @app.post("/retention/<int:action_id>/outcome")
    @login_required
    def retention_outcome(action_id):
        outcome = request.form.get("outcome", "").strip()
        if outcome not in {"Pending", "Retained", "Churned"}:
            abort(400, description="Outcome must be Pending, Retained, or Churned.")
        try:
            updated = db.update_retention_outcome(action_id, outcome)
        except Exception as exc:
            return render_template("retention.html", **base_context(
                heading="Retention Actions", actions=[], error=str(exc),
                retention_chart=[], campaign_metrics=[], outcome_rate=None,
                estimated_charge_proxy=0,
            )), 503
        if not updated:
            abort(404, description="Retention action not found.")
        return redirect(url_for("retention"))

    @app.get("/trends")
    @login_required
    def trends():
        try:
            monthly = db.snapshot_monthly_trends()
            previous = None
            quarter_groups = {}
            for row in monthly:
                churn_rate = row.get("churn_rate")
                revenue = row.get("monthly_revenue")
                row["churn_rate_change"] = (
                    round((float(churn_rate) - float(previous["churn_rate"])) * 100, 2)
                    if previous and churn_rate is not None and previous.get("churn_rate") is not None
                    else None
                )
                row["revenue_change"] = (
                    round(float(revenue) - float(previous["monthly_revenue"]), 2)
                    if previous and revenue is not None and previous.get("monthly_revenue") is not None
                    else None
                )
                previous = row
                quarter = f"{row['month'][:4]}-Q{(int(row['month'][5:7]) - 1) // 3 + 1}"
                group = quarter_groups.setdefault(quarter, {
                    "quarter": quarter, "customers": 0, "churned": 0,
                    "known_outcomes": 0, "monthly_revenue": 0.0,
                    "churned_revenue": 0.0,
                })
                group["customers"] += int(row.get("customers") or 0)
                group["churned"] += int(row.get("churned") or 0)
                group["known_outcomes"] += int(row.get("known_outcomes") or 0)
                group["monthly_revenue"] += float(row.get("monthly_revenue") or 0)
                group["churned_revenue"] += float(row.get("churned_revenue") or 0)
            quarterly = []
            previous_quarter_rate = None
            for group in quarter_groups.values():
                group["churn_rate"] = (
                    group["churned"] / group["known_outcomes"]
                    if group["known_outcomes"] else None
                )
                group["churn_rate_change"] = (
                    round((group["churn_rate"] - previous_quarter_rate) * 100, 2)
                    if group["churn_rate"] is not None and previous_quarter_rate is not None
                    else None
                )
                group["monthly_revenue"] = round(group["monthly_revenue"], 2)
                group["churned_revenue"] = round(group["churned_revenue"], 2)
                if group["churn_rate"] is not None:
                    previous_quarter_rate = group["churn_rate"]
                quarterly.append(group)
            error = None
        except Exception as exc:
            monthly, quarterly, error = [], [], str(exc)
        return render_template(
            "trends.html",
            **base_context(heading="Historical Trends", monthly=monthly,
                           quarterly=quarterly, error=error),
        )

    @app.post("/trends/import")
    @login_required
    def import_trends():
        try:
            rows = parse_snapshot_csv(request.files.get("snapshot_file"))
            imported = db.import_customer_snapshots(rows)
            return redirect(url_for("trends", imported=imported))
        except ValueError as exc:
            error = str(exc)
            status_code = 422
        except Exception as exc:
            error = f"Snapshot import failed: {exc}"
            status_code = 503
        try:
            monthly = db.snapshot_monthly_trends()
            quarterly = []
        except Exception:
            monthly, quarterly = [], []
        return render_template(
            "trends.html",
            **base_context(heading="Historical Trends", monthly=monthly,
                           quarterly=quarterly, error=error),
        ), status_code

    @app.get("/monitoring")
    @login_required
    def monitoring():
        payload = model_monitoring_payload()
        return render_template(
            "monitoring.html",
            **base_context(heading="Model Monitoring", monitoring=payload),
        )

    @app.get("/model")
    @login_required
    def model_page():
        # Model Lab reuses the same saved-prediction statistics shown on the dashboard.
        # Keep the template context explicit so a database issue cannot leave Jinja
        # with an undefined `stats` object.
        stats = {"total": 0, "high": 0, "medium": 0, "low": 0, "avg": 0}
        error = None
        try:
            raw = db.prediction_stats() or {}
            stats = {
                "total": int(raw.get("total") or 0),
                "high": int(raw.get("high_risk") or 0),
                "medium": int(raw.get("medium_risk") or 0),
                "low": int(raw.get("low_risk") or 0),
                "avg": round(float(raw.get("avg_probability") or 0) * 100, 1),
            }
        except Exception as exc:
            error = str(exc)
        return render_template(
            "model.html",
            **base_context(
                heading="Model Lab",
                metrics=METRICS,
                stats=stats,
                model=METRICS.get("best_model", "Unknown"),
                metrics_selection=METRICS.get("selection_metric", "Cross-validation"),
                error=error,
            ),
        )

    @app.get("/explain")
    @login_required
    def explain_page():
        return render_template("explain.html", **base_context(heading="Explainability", error=None))

    @app.get("/customers")
    @login_required
    def customers():
        q = request.args.get("q", "").strip()
        error = None
        try:
            saved = db.list_customers(q, 100)
        except Exception as exc:
            saved, error = [], str(exc)
        return render_template("customers.html", **base_context(
            heading="Customers", customers=saved, q=q, total=len(saved), error=error
        ))

    @app.get("/customers/<customer_id>")
    @login_required
    def customer_profile(customer_id: str):
        customer = None
        source = "Application customer"
        try:
            customer = db.get_customer(customer_id)
        except Exception:
            customer = None
        if customer is None and not DF.empty:
            match = DF[DF["CustomerID"].astype(str).eq(customer_id)]
            if not match.empty:
                customer = match.iloc[0].to_dict()
                source = "Training dataset customer"
        if customer is None:
            abort(404, description="Customer not found.")
        try:
            latest = db.latest_prediction(customer_id)
            history = db.prediction_history(customer_id, 30)
        except Exception:
            latest, history = None, []
        customer_values = {}
        for key, value in customer.items():
            customer_values[str(key)] = value
        return render_template("customer_profile.html", **base_context(
            heading="Customer Profile", customer=customer, customer_id=customer_id, source=source, latest=latest,
            history=history, customer_values=customer_values
        ))

    # ------------------------- REST API -------------------------
    @app.get("/api/health")
    def api_health():
        status = db.db_status()
        model_ok = MODEL is not None
        db_ok = bool(status.get("ok"))
        overall = "ok" if model_ok and db_ok else "degraded" if model_ok else "error"
        return jsonify({
            "status": overall,
            "service": "ChurnGuard AI REST API",
            "model_loaded": model_ok,
            "model_version": METRICS.get("model_version"),
            "best_model": METRICS.get("best_model"),
            "database": status,
        })

    @app.post("/api/login")
    def api_login():
        payload = request.get_json(silent=True) or {}
        username = str(payload.get("username", "")).strip()
        password = str(payload.get("password", ""))
        if not username or not password:
            return jsonify({"error": "username and password are required"}), 400
        try:
            if not db.db_status().get("ok"):
                db.ensure_database()
            user = db.authenticate(username, password, verify_password)
        except Exception as exc:
            return jsonify({"error": f"Database connection failed: {exc}"}), 503
        if not user:
            return jsonify({"error": "Invalid username or password"}), 401
        session.clear()
        session["user"] = {"id": user["id"], "username": user["username"], "role": user["role"]}
        return jsonify({"message": "Authenticated", "user": session["user"]})

    @app.post("/api/logout")
    @api_login_required
    def api_logout():
        session.clear()
        return jsonify({"message": "Logged out"})

    @app.get("/api/stats")
    @api_login_required
    def api_stats():
        return jsonify(db.prediction_stats() or {})

    @app.get("/api/customers")
    @api_login_required
    def api_customers():
        q = request.args.get("q", "").strip()
        try:
            limit = parse_api_limit(request.args.get("limit"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        rows = db.list_customers(q, limit)
        return jsonify({"count": len(rows), "customers": rows})

    @app.get("/api/customers/<customer_id>")
    @api_login_required
    def api_customer(customer_id: str):
        row = db.get_customer(customer_id)
        if row is None:
            return jsonify({"error": "Customer not found"}), 404
        return jsonify(row)

    @app.post("/api/predict")
    @api_login_required
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        customer_id = str(payload.get("customer_id", "")).strip()
        values = payload.get("values")
        if not customer_id or not isinstance(values, dict):
            return jsonify({"error": "customer_id and values are required."}), 400
        customer = dict(values)
        customer.pop("CustomerID", None)
        customer.pop("Churn", None)
        valid, errors = parse_customer(customer)
        if errors:
            return jsonify({"error": "Validation failed", "details": errors}), 422
        try:
            return jsonify(predict_and_store(customer_id, valid))
        except Exception as exc:
            return jsonify({"error": f"Prediction failed: {exc}"}), 500

    @app.get("/api/predictions")
    @api_login_required
    def api_predictions():
        q = request.args.get("q", "")
        risk = request.args.get("risk", "")
        try:
            limit = parse_api_limit(request.args.get("limit"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"predictions": db.search_predictions(q.strip(), risk.strip(), limit)})

    @app.get("/api/model")
    @api_login_required
    def api_model():
        return jsonify(METRICS)

    @app.get("/api/retention")
    @api_login_required
    def api_retention():
        try:
            limit = parse_api_limit(request.args.get("limit"))
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"actions": db.recent_actions(limit)})

    @app.post("/api/retention")
    @api_login_required
    def api_retention_create():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify({"error": "Request body must be a JSON object."}), 400
        values, errors = validate_retention_action(
            payload.get("customer_id"),
            payload.get("action"),
            payload.get("notes", ""),
            payload.get("status", "Planned"),
        )
        if errors:
            return jsonify({"error": "Validation failed.", "details": errors}), 422
        db.save_retention_action(
            values["customer_id"], values["action"], values["notes"], values["status"]
        )
        return jsonify({"message": "Retention action saved"}), 201

    @app.get("/health")
    def health_alias():
        return api_health()

    @app.errorhandler(404)
    def not_found(error):
        if request.path.startswith("/api/"):
            return jsonify({"error": getattr(error, "description", "Not found")}), 404
        return "<h1>404</h1><p>Page not found.</p><p><a href='/'>Return to dashboard</a></p>", 404


app = create_app()

if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes"}
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")), debug=debug)
