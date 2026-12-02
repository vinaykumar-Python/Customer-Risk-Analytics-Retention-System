from app import db
from webapp import model_monitoring_payload


def main() -> int:
    status = db.db_status()
    if not status.get("ok"):
        raise RuntimeError("Database unavailable: " + str(status.get("message", "unknown error")))

    report = model_monitoring_payload()
    if report.get("error"):
        raise RuntimeError("Monitoring query failed: " + str(report["error"]))

    db.record_monitoring_evaluation(report)
    print("Monitoring evaluation recorded.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("Monitoring evaluation failed: " + str(exc))
        raise SystemExit(1)
