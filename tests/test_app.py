from io import BytesIO

import pytest

import webapp as churn_app
from webapp import parse_snapshot_csv


def test_health_reports_database_degradation_without_failing(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {
        'ok': False, 'message': 'Database unavailable',
    })
    response = churn_app.app.test_client().get('/api/health')
    assert response.status_code == 200
    assert response.json['model_loaded'] is True
    assert response.json['status'] == 'degraded'
    assert response.json['database']['ok'] is False


def test_database_creation_setting_is_explicit_and_validated(monkeypatch):
    monkeypatch.setenv('MYSQL_CREATE_DATABASE', 'false')
    assert churn_app.db._database_auto_create_enabled() is False

    monkeypatch.setenv('MYSQL_CREATE_DATABASE', 'true')
    assert churn_app.db._database_auto_create_enabled() is True

    monkeypatch.setenv('MYSQL_CREATE_DATABASE', 'sometimes')
    with pytest.raises(ValueError, match='MYSQL_CREATE_DATABASE'):
        churn_app.db._database_auto_create_enabled()


def test_api_list_routes_reject_malformed_limits():
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    for path in ('/api/customers?limit=abc', '/api/predictions?limit=abc', '/api/retention?limit=abc'):
        response = client.get(path)
        assert response.status_code == 400
        assert response.json == {'error': 'limit must be an integer.'}


def test_api_list_routes_keep_limits_within_existing_bounds(monkeypatch):
    received_limits = []
    monkeypatch.setattr(churn_app.db, 'list_customers', lambda q, limit: received_limits.append(limit) or [])
    monkeypatch.setattr(churn_app.db, 'search_predictions', lambda q, risk, limit: received_limits.append(limit) or [])
    monkeypatch.setattr(churn_app.db, 'recent_actions', lambda limit: received_limits.append(limit) or [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    for path in ('/api/customers?limit=0', '/api/predictions?limit=500', '/api/retention'):
        assert client.get(path).status_code == 200

    assert received_limits == [1, 100, 50]


def test_login_page():
    response = churn_app.app.test_client().get('/login')
    assert response.status_code == 200
    assert 'Sign in' in response.text


def test_protected_route_redirects():
    response = churn_app.app.test_client().get('/predict', follow_redirects=False)
    assert response.status_code == 302
    assert '/login' in response.headers['Location']


def test_api_docs_removed_from_business_ui():
    response = churn_app.app.test_client().get('/api/docs')
    assert response.status_code == 404


def test_prediction_probability_range():
    assert churn_app.MODEL is not None
    sample = churn_app.DF.iloc[0].drop(labels=['CustomerID', 'Churn']).to_dict()
    values, errors = churn_app.parse_customer(sample)
    assert not errors
    from app.ml import predict_customer
    probability = predict_customer(churn_app.MODEL, values)
    assert 0 <= probability <= 1


def test_customer_validation_rejects_fractional_integer_fields():
    sample = churn_app.DF.iloc[0].drop(labels=['CustomerID', 'Churn']).to_dict()
    sample['Tenure'] = 1.5

    _, errors = churn_app.parse_customer(sample)

    assert 'Tenure must be a valid whole number.' in errors


def test_api_retention_requires_valid_json_fields(monkeypatch):
    saved = []
    monkeypatch.setattr(churn_app.db, 'save_retention_action', lambda *args: saved.append(args))
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    not_object = client.post('/api/retention', json=['C100', 'Contact customer'])
    invalid = client.post('/api/retention', json={
        'customer_id': 'C100',
        'action': ['Contact customer'],
    })
    valid = client.post('/api/retention', json={
        'customer_id': ' C100 ',
        'action': ' Contact customer ',
        'notes': ' Review account ',
    })

    assert not_object.status_code == 400
    assert invalid.status_code == 422
    assert valid.status_code == 201
    assert saved == [('C100', 'Contact customer', 'Review account', 'Planned')]


def test_model_page_shows_baseline_comparison():
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = 'pytest-admin'

    response = client.get('/model')

    assert response.status_code == 200
    assert b'Held-out model comparison' in response.data
    assert b'Logistic Regression' in response.data
    assert b'Majority Class' in response.data


def test_snapshot_upload_requires_real_dated_rows(monkeypatch):
    imported = {}
    monkeypatch.setattr(churn_app.db, 'import_customer_snapshots',
                        lambda rows: imported.setdefault('rows', rows) or len(rows))
    monkeypatch.setattr(churn_app.db, 'snapshot_monthly_trends', lambda: [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.post('/trends/import', data={
        'snapshot_file': (BytesIO(
            b'CustomerID,SnapshotMonth,MonthlyCharges,Churn\nC100,2025-01,50,No\n'
        ), 'snapshots.csv'),
    }, content_type='multipart/form-data')

    assert response.status_code == 302
    assert imported['rows'][0]['customer_id'] == 'C100'
    assert imported['rows'][0]['snapshot_month'] == '2025-01-01'
    assert imported['rows'][0]['churned'] == 0


def test_snapshot_upload_rejects_undated_rows(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'snapshot_monthly_trends', lambda: [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.post('/trends/import', data={
        'snapshot_file': (BytesIO(
            b'CustomerID,MonthlyCharges,Churn\nC100,50,No\n'
        ), 'snapshots.csv'),
    }, content_type='multipart/form-data')

    assert response.status_code == 422
    assert b'SnapshotMonth' in response.data


def test_snapshot_parser_rejects_fractional_tenure_and_nonfinite_charges():
    fractional_tenure = BytesIO(
        b'CustomerID,SnapshotMonth,Tenure\nC100,2025-01,2.5\n'
    )
    fractional_tenure.filename = 'snapshots.csv'
    with pytest.raises(ValueError, match='whole number'):
        parse_snapshot_csv(fractional_tenure)

    nonfinite_charges = BytesIO(
        b'CustomerID,SnapshotMonth,MonthlyCharges\nC100,2025-01,inf\n'
    )
    nonfinite_charges.filename = 'snapshots.csv'
    with pytest.raises(ValueError, match='finite'):
        parse_snapshot_csv(nonfinite_charges)


def test_analytics_service_count_matches_model_definition(monkeypatch):
    import pandas as pd

    monkeypatch.setattr(churn_app, 'DF', pd.DataFrame({
        'CustomerID': ['C100', 'C200'],
        'Churn': ['No', 'Yes'],
        'Tenure': [12, 3],
        'MonthlyCharges': [50, 60],
        'TotalCharges': [600, 180],
        'PhoneService': ['Yes', 'No'],
        'MultipleLines': ['Yes', 'Yes'],
        'OnlineSecurity': ['No', 'No'],
        'OnlineBackup': ['No', 'No'],
        'DeviceProtection': ['No', 'No'],
        'TechSupport': ['No', 'No'],
        'StreamingTV': ['No', 'No'],
        'StreamingMovies': ['No', 'No'],
    }))
    monkeypatch.setattr(churn_app.db, 'prediction_stats', lambda: {})

    analytics = churn_app.analytics_payload()

    assert analytics['services'] == [
        {'label': '0', 'churn_rate': 100.0, 'customers': 1},
        {'label': '1', 'churn_rate': 0.0, 'customers': 1},
    ]


def test_trends_and_monitoring_pages_render(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'snapshot_monthly_trends', lambda: [])
    monkeypatch.setattr(churn_app.db, 'model_version_history', lambda: [])
    monkeypatch.setattr(churn_app.db, 'labeled_predictions', lambda: [])
    monkeypatch.setattr(churn_app.db, 'recent_predictions', lambda limit: [])
    monkeypatch.setattr(churn_app.db, 'list_customers', lambda q='', limit=100: [])
    monkeypatch.setattr(churn_app.db, 'monitoring_evaluation_history', lambda: [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    trends = client.get('/trends')
    monitoring = client.get('/monitoring')

    assert trends.status_code == 200
    assert b'No dated customer snapshots' in trends.data
    assert monitoring.status_code == 200
    assert b'Model version history' in monitoring.data


def test_trends_page_aggregates_real_months_to_quarters(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'snapshot_monthly_trends', lambda: [
        {'month': '2025-01', 'customers': 10, 'churned': 2, 'known_outcomes': 10,
         'churn_rate': 0.2, 'monthly_revenue': 500, 'churned_revenue': 100},
        {'month': '2025-02', 'customers': 10, 'churned': 3, 'known_outcomes': 10,
         'churn_rate': 0.3, 'monthly_revenue': 550, 'churned_revenue': 150},
    ])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/trends')

    assert response.status_code == 200
    assert b'2025-Q1' in response.data
    assert b'1050.00' in response.data


def test_monitoring_reports_labeled_outcomes_by_model_version(monkeypatch):
    version = churn_app.METRICS['model_version']
    monkeypatch.setattr(churn_app.db, 'model_version_history', lambda: [{
        'model_version': version,
        'metrics': churn_app.METRICS,
    }])
    monkeypatch.setattr(churn_app.db, 'labeled_predictions', lambda: [
        {'model_version': version, 'actual_churn': 0, 'churn_probability': 0.1},
        {'model_version': version, 'actual_churn': 1, 'churn_probability': 0.9},
    ])
    monkeypatch.setattr(churn_app.db, 'recent_predictions', lambda limit: [])
    monkeypatch.setattr(churn_app.db, 'list_customers', lambda q='', limit=100: [])
    monkeypatch.setattr(churn_app.db, 'monitoring_evaluation_history', lambda: [])

    report = churn_app.model_monitoring_payload()

    assert report['labeled_predictions'] == 2
    assert report['performance']['model_version'] == version
    assert report['performance']['accuracy'] == 1


def test_retention_outcome_update_is_validated(monkeypatch):
    updates = []
    monkeypatch.setattr(
        churn_app.db, 'update_retention_outcome',
        lambda action_id, outcome: updates.append((action_id, outcome)) or True,
    )
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    valid = client.post('/retention/12/outcome', data={'outcome': 'Retained'})
    invalid = client.post('/retention/12/outcome', data={'outcome': 'Unknown'})

    assert valid.status_code == 302
    assert updates == [(12, 'Retained')]
    assert invalid.status_code == 400


def test_retention_page_labels_recorded_outcomes_and_charge_proxy(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {
        'ok': False, 'message': 'Database unavailable',
    })
    monkeypatch.setattr(churn_app.db, 'recent_actions', lambda: [])
    monkeypatch.setattr(churn_app.db, 'retention_performance', lambda: [{
        'action': 'Contact customer', 'actions': 2, 'measured': 1,
        'retained': 1, 'churned': 0, 'estimated_monthly_charge_proxy': 75.0,
    }])
    monkeypatch.setattr(churn_app.db, 'retention_estimated_charge_proxy', lambda: 75.0)
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/retention')

    assert response.status_code == 200
    assert b'Recorded retention outcome rate' in response.data
    assert b'not verified revenue saved' in response.data
    assert b'75.00' in response.data


def test_monitoring_suppresses_unreliable_psi_for_small_samples(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'model_version_history', lambda: [])
    monkeypatch.setattr(churn_app.db, 'labeled_predictions', lambda: [])
    monkeypatch.setattr(churn_app.db, 'recent_predictions', lambda limit: [
        {'churn_probability': 0.9},
    ])
    monkeypatch.setattr(churn_app.db, 'list_customers', lambda q='', limit=100: [
        {'tenure': 12, 'monthly_charges': 60},
    ])
    monkeypatch.setattr(churn_app.db, 'monitoring_evaluation_history', lambda: [])

    report = churn_app.model_monitoring_payload()

    assert report['drift']
    assert all(item['status'] == 'Insufficient sample' for item in report['drift'])
    assert all(item['psi'] is None for item in report['drift'])
