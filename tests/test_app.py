from io import BytesIO

import pytest

import webapp as churn_app
from webapp import parse_snapshot_csv


def csrf_headers(client):
    token = 'test-csrf-token'
    with client.session_transaction() as session:
        session['_csrf_token'] = token
    return {'X-CSRF-Token': token}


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


def test_auto_database_initialization_setting_is_explicit_and_validated(monkeypatch):
    monkeypatch.setenv('AUTO_INIT_DATABASE', 'false')
    assert churn_app.db.auto_init_database_enabled() is False

    monkeypatch.setenv('AUTO_INIT_DATABASE', 'true')
    assert churn_app.db.auto_init_database_enabled() is True

    monkeypatch.setenv('AUTO_INIT_DATABASE', 'sometimes')
    with pytest.raises(ValueError, match='AUTO_INIT_DATABASE'):
        churn_app.db.auto_init_database_enabled()


def test_production_rejects_process_local_rate_limit_storage(monkeypatch):
    monkeypatch.setenv('APP_SECRET_KEY', 'p' * 32)
    monkeypatch.setenv('APP_ENV', 'production')
    monkeypatch.setenv('RATELIMIT_STORAGE_URI', 'memory://')

    with pytest.raises(RuntimeError, match='shared RATELIMIT_STORAGE_URI'):
        churn_app.create_app()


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


def test_currency_symbol_is_configurable(monkeypatch):
    monkeypatch.setenv('CURRENCY_SYMBOL', 'USD')
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True, 'message': 'MySQL connected'})

    with churn_app.app.test_request_context('/'):
        assert churn_app.base_context()['currency_symbol'] == 'USD'


def test_batch_prediction_uses_vectorized_inference_and_bulk_persistence(monkeypatch):
    saved = {}
    monkeypatch.setattr(
        churn_app.db,
        'save_batch_predictions',
        lambda customers, predictions: saved.update(
            customers=customers, predictions=predictions,
        ),
    )
    monkeypatch.setattr(
        churn_app,
        'explanation',
        lambda *args: (_ for _ in ()).throw(AssertionError('batch should not calculate per-row explanations')),
    )
    monkeypatch.setattr(
        churn_app,
        'predict_and_store',
        lambda *args: (_ for _ in ()).throw(AssertionError('batch should use vectorized scoring')),
    )
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}
    headers = csrf_headers(client)
    upload = BytesIO(churn_app.DF.iloc[:2].to_csv(index=False).encode('utf-8'))

    response = client.post(
        '/batch-predict',
        data={'file': (upload, 'customers.csv')},
        content_type='multipart/form-data',
        headers=headers,
    )

    assert response.status_code == 200
    assert b'Processed' in response.data
    assert len(saved['customers']) == len(saved['predictions']) == 2
    assert saved['customers'][0]['customer_id'] == churn_app.DF.iloc[0]['CustomerID']


def test_batch_prediction_persists_customers_and_scores_in_one_transaction(monkeypatch):
    from contextlib import contextmanager

    calls = []

    class Cursor:
        def executemany(self, query, rows):
            calls.append((query, rows))

        def close(self):
            pass

    class Connection:
        committed = False

        def cursor(self):
            return Cursor()

        def commit(self):
            self.committed = True

    connection = Connection()

    @contextmanager
    def fake_connection():
        yield connection

    monkeypatch.setattr(churn_app.db, 'connection', fake_connection)
    monkeypatch.setattr(churn_app.db, 'BATCH_WRITE_SIZE', 1)
    churn_app.db.save_batch_predictions(
        [
            {'customer_id': 'C100', 'tenure': 10},
            {'customer_id': 'C200', 'tenure': 20},
        ],
        [
            ('C100', 0.8, 'HIGH', 'Review', 'model-v1'),
            ('C200', 0.3, 'LOW', 'Monitor', 'model-v1'),
        ],
    )

    assert len(calls) == 4
    assert connection.committed
    assert 'INSERT INTO customers' in calls[0][0]
    assert 'INSERT INTO predictions' in calls[1][0]
    with pytest.raises(ValueError, match='matching lengths'):
        churn_app.db.save_batch_predictions([], [('C100', 0.8, 'HIGH', 'Review', 'model-v1')])


def test_login_page():
    response = churn_app.app.test_client().get('/login')
    assert response.status_code == 200
    assert 'Sign in' in response.text
    assert 'name="csrf_token"' in response.text


def test_login_and_api_mutations_require_csrf_tokens():
    client = churn_app.app.test_client()
    login_page = client.get('/login')
    assert login_page.status_code == 200

    missing_form_token = client.post('/login', data={})
    assert missing_form_token.status_code == 400
    assert b'CSRF token' in missing_form_token.data

    api_token = client.get('/api/csrf-token').json['csrf_token']
    accepted_token = client.post(
        '/api/login',
        json={},
        headers={'X-CSRF-Token': api_token},
    )
    assert accepted_token.status_code == 400
    assert accepted_token.json == {'error': 'username and password are required'}

    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}
    missing_api_token = client.post('/api/retention', json={})
    assert missing_api_token.status_code == 400
    assert missing_api_token.json == {'error': 'Missing or invalid CSRF token.'}


def test_logout_requires_a_csrf_protected_post():
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}
    headers = csrf_headers(client)

    assert client.get('/logout').status_code == 405
    response = client.post('/logout', headers=headers)

    assert response.status_code == 302
    with client.session_transaction() as session:
        assert 'user' not in session


def test_login_errors_do_not_expose_database_details(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True})
    monkeypatch.setattr(
        churn_app.db,
        'authenticate',
        lambda *args: (_ for _ in ()).throw(RuntimeError('mysql.internal credential detail')),
    )
    client = churn_app.app.test_client()
    client.get('/login')
    with client.session_transaction() as session:
        token = session['_csrf_token']

    response = client.post('/login', data={
        'username': 'operator',
        'password': 'invalid',
        'csrf_token': token,
    }, environ_base={'REMOTE_ADDR': '198.51.100.91'})

    assert response.status_code == 503
    assert b'Sign-in is temporarily unavailable.' in response.data
    assert b'mysql.internal' not in response.data


def test_api_login_rotates_csrf_token(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True})
    monkeypatch.setattr(churn_app.db, 'authenticate', lambda *args: {
        'id': 7, 'username': 'operator', 'role': 'admin',
    })
    client = churn_app.app.test_client()
    initial_token = client.get('/api/csrf-token').json['csrf_token']

    response = client.post('/api/login', json={
        'username': 'operator',
        'password': 'secret',
    }, headers={'X-CSRF-Token': initial_token})

    assert response.status_code == 200
    replacement_token = response.json['csrf_token']
    assert replacement_token
    assert replacement_token != initial_token


def test_login_does_not_run_schema_ddl_when_auto_init_is_disabled(monkeypatch):
    monkeypatch.setenv('AUTO_INIT_DATABASE', 'false')
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': False})
    monkeypatch.setattr(
        churn_app.db,
        'ensure_database',
        lambda: (_ for _ in ()).throw(AssertionError('schema DDL must not run')),
    )
    client = churn_app.app.test_client()
    client.get('/login')
    with client.session_transaction() as session:
        token = session['_csrf_token']

    response = client.post('/login', data={
        'username': 'operator',
        'password': 'secret',
        'csrf_token': token,
    }, environ_base={'REMOTE_ADDR': '198.51.100.93'})

    assert response.status_code == 503
    assert b'Sign-in is temporarily unavailable.' in response.data


def test_login_attempts_are_rate_limited(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True})
    monkeypatch.setattr(churn_app.db, 'authenticate', lambda *args: None)
    client = churn_app.app.test_client()
    client.get('/login')
    with client.session_transaction() as session:
        token = session['_csrf_token']

    responses = [
        client.post('/login', data={
            'username': 'operator',
            'password': 'invalid',
            'csrf_token': token,
        }, environ_base={'REMOTE_ADDR': '198.51.100.92'})
        for _ in range(6)
    ]

    assert [response.status_code for response in responses] == [401, 401, 401, 401, 401, 429]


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
    headers = csrf_headers(client)

    not_object = client.post('/api/retention', json=['C100', 'Contact customer'], headers=headers)
    invalid = client.post('/api/retention', json={
        'customer_id': 'C100',
        'action': ['Contact customer'],
    }, headers=headers)
    valid = client.post('/api/retention', json={
        'customer_id': ' C100 ',
        'action': ' Contact customer ',
        'notes': ' Review account ',
    }, headers=headers)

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
    assert b'Model comparison' in response.data
    assert b'Logistic Regression' in response.data
    assert b'Majority Class' not in response.data
    assert b'Accuracy' not in response.data
    assert b'Brier' not in response.data
    assert b'modelCompareChart' in response.data
    assert b'Top-decile lift' in response.data


def test_snapshot_upload_requires_real_dated_rows(monkeypatch):
    imported = {}
    monkeypatch.setattr(churn_app.db, 'import_customer_snapshots',
                        lambda rows: imported.setdefault('rows', rows) or len(rows))
    monkeypatch.setattr(churn_app.db, 'snapshot_monthly_trends', lambda: [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}
    headers = csrf_headers(client)

    response = client.post('/trends/import', data={
        'csrf_token': headers['X-CSRF-Token'],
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
    headers = csrf_headers(client)

    response = client.post('/trends/import', data={
        'csrf_token': headers['X-CSRF-Token'],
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


def test_dashboard_shows_saved_predictions_without_sample_metrics(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True, 'message': 'MySQL connected'})
    monkeypatch.setattr(churn_app.db, 'prediction_stats', lambda: {
        'total': 4, 'high_risk': 2, 'medium_risk': 1, 'low_risk': 1, 'avg_probability': 0.6,
    })
    monkeypatch.setattr(churn_app.db, 'recent_predictions', lambda limit: [{
        'customer_id': 'C100', 'churn_probability': 0.9, 'risk_level': 'HIGH', 'created_at': 'Today',
    }])
    monkeypatch.setattr(churn_app.db, 'saved_customer_risk', lambda limit: [{
        'customer_id': 'C100', 'churn_probability': 0.9, 'risk_level': 'HIGH',
    }])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/')

    assert response.status_code == 200
    assert b'Saved prediction distribution' in response.data
    assert b'Customers to review' in response.data
    assert b'Recent predictions' in response.data
    assert b'Advanced tools' not in response.data
    assert b'href="/customers">Customers</a>' in response.data
    assert b'href="/predict">Predict Churn</a>' in response.data
    assert b'href="/trends">Analytics</a>' in response.data
    assert b'href="/monitoring">Model Monitoring</a>' in response.data
    assert b'Explainability' not in response.data
    assert b'prediction_risk' in response.data
    assert b'Observed Churn' in response.data
    assert b'Model ROC-AUC' in response.data
    assert b'<strong>7,043</strong>' in response.data
    assert b'<strong>2</strong>' in response.data
    assert b'<strong>26.54%</strong>' in response.data
    assert b'<strong>84.62%</strong>' in response.data
    assert b'Average saved risk' not in response.data
    assert b'Monthly revenue at risk' not in response.data
    assert b'Saved risk snapshot' not in response.data


def test_dashboard_shows_safe_message_when_saved_data_fails(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True, 'message': 'MySQL connected'})
    monkeypatch.setattr(
        churn_app.db,
        'prediction_stats',
        lambda: (_ for _ in ()).throw(RuntimeError('database-password-detail')),
    )
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/')

    assert response.status_code == 200
    assert b'Saved prediction data is temporarily unavailable.' in response.data
    assert b'database-password-detail' not in response.data
    assert b'<strong>Unavailable</strong>' in response.data


def test_dashboard_hides_risk_chart_when_there_are_no_predictions(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True, 'message': 'MySQL connected'})
    monkeypatch.setattr(churn_app.db, 'prediction_stats', lambda: {
        'total': 0, 'high_risk': 0, 'medium_risk': 0, 'low_risk': 0,
    })
    monkeypatch.setattr(churn_app.db, 'recent_predictions', lambda limit: [])
    monkeypatch.setattr(churn_app.db, 'saved_customer_risk', lambda limit: [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/')

    assert response.status_code == 200
    assert b'id="riskChart"' not in response.data


def test_empty_history_and_retention_data_do_not_render_charts(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True, 'message': 'MySQL connected'})
    monkeypatch.setattr(churn_app.db, 'search_predictions', lambda q, risk: [])
    monkeypatch.setattr(churn_app.db, 'recent_actions', lambda: [])
    monkeypatch.setattr(churn_app.db, 'retention_performance', lambda: [])
    monkeypatch.setattr(churn_app.db, 'retention_estimated_charge_proxy', lambda: 0)
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    history = client.get('/history')
    retention = client.get('/retention')

    assert history.status_code == 200
    assert b'id="historyRiskChart"' not in history.data
    assert retention.status_code == 200
    assert b'id="retentionStatusChart"' not in retention.data
    assert b'Recorded retention outcome rate' not in retention.data
    assert b'Estimated one-month charge proxy' not in retention.data


def test_customer_profile_omits_duplicate_and_empty_charts(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'db_status', lambda: {'ok': True, 'message': 'MySQL connected'})
    monkeypatch.setattr(churn_app.db, 'get_customer', lambda customer_id: {
        'customer_id': customer_id, 'tenure': 12, 'monthly_charges': 50.0,
        'contract_type': 'Month-to-month', 'phone_service': 'Yes',
    })
    monkeypatch.setattr(churn_app.db, 'latest_prediction', lambda customer_id: None)
    monkeypatch.setattr(churn_app.db, 'prediction_history', lambda customer_id, limit: [])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/customers/C100')

    assert response.status_code == 200
    assert b'id="customerFinancialChart"' not in response.data
    assert b'id="customerServicesChart"' not in response.data
    assert b'id="customerHistoryChart"' not in response.data
    assert b'Financial profile' not in response.data
    assert b'Service footprint' not in response.data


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
    assert b'id="monthlyChurnChart"' not in trends.data
    assert b'id="monthlyRevenueChart"' not in trends.data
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
    assert b'id="monthlyChurnChart"' in response.data
    assert b'id="monthlyRevenueChart"' in response.data


def test_trends_only_render_charts_for_available_metrics(monkeypatch):
    monkeypatch.setattr(churn_app.db, 'snapshot_monthly_trends', lambda: [
        {'month': '2025-01', 'customers': 10, 'churned': 0, 'known_outcomes': 0,
         'churn_rate': None, 'monthly_revenue': 500, 'churned_revenue': 0},
    ])
    client = churn_app.app.test_client()
    with client.session_transaction() as session:
        session['user'] = {'username': 'pytest-admin'}

    response = client.get('/trends')

    assert response.status_code == 200
    assert b'id="monthlyChurnChart"' not in response.data
    assert b'id="monthlyRevenueChart"' in response.data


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
    headers = csrf_headers(client)

    valid = client.post('/retention/12/outcome', data={
        'outcome': 'Retained', 'csrf_token': headers['X-CSRF-Token'],
    })
    invalid = client.post('/retention/12/outcome', data={
        'outcome': 'Unknown', 'csrf_token': headers['X-CSRF-Token'],
    })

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
