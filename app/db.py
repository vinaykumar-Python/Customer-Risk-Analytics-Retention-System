import os
import json
import re
from contextlib import contextmanager
try:
    import mysql.connector
except ImportError:
    mysql = None
else:
    mysql = mysql.connector
from dotenv import load_dotenv
from pathlib import Path
from .security import hash_password

BASE = Path(__file__).resolve().parents[1]
load_dotenv(BASE / '.env')


def config():
    return {
        'host': os.getenv('MYSQL_HOST', '127.0.0.1'),
        'port': int(os.getenv('MYSQL_PORT', '3306')),
        'user': os.getenv('MYSQL_USER', ''),
        'password': os.getenv('MYSQL_PASSWORD', ' '),
        'database': os.getenv('MYSQL_DATABASE', 'churn_db'),
    }


def _database_auto_create_enabled():
    value = os.getenv('MYSQL_CREATE_DATABASE', 'true').strip().lower()
    if value not in {'1', 'true', 'yes', '0', 'false', 'no'}:
        raise ValueError('MYSQL_CREATE_DATABASE must be true or false.')
    return value in {'1', 'true', 'yes'}


def auto_init_database_enabled():
    value = os.getenv('AUTO_INIT_DATABASE', 'true').strip().lower()
    if value not in {'1', 'true', 'yes', '0', 'false', 'no'}:
        raise ValueError('AUTO_INIT_DATABASE must be true or false.')
    return value in {'1', 'true', 'yes'}


@contextmanager
def connection():
    if mysql is None:
        raise RuntimeError('mysql-connector-python is not installed. Run: pip install -r requirements.txt')
    conn = mysql.connect(**config())
    try:
        yield conn
    finally:
        if conn.is_connected():
            conn.close()


def ensure_database():
    username = os.getenv('ADMIN_USERNAME', '').strip()
    password = os.getenv('ADMIN_PASSWORD', '')
    if not username or not password:
        raise RuntimeError('Set ADMIN_USERNAME and ADMIN_PASSWORD in .env before initializing MySQL.')

    cfg = config()
    if not cfg['user']:
        raise RuntimeError('Set MYSQL_USER and MYSQL_PASSWORD before initializing MySQL.')
    database = cfg['database']
    if re.fullmatch(r'[A-Za-z0-9_-]{1,64}', database) is None:
        raise ValueError('MYSQL_DATABASE must be a valid MySQL database identifier.')
    if mysql is None:
        raise RuntimeError('mysql-connector-python is not installed. Run: pip install -r requirements.txt')
    if _database_auto_create_enabled():
        cfg.pop('database')
        conn = mysql.connect(**cfg)
        try:
            cur = conn.cursor()
            cur.execute(f"CREATE DATABASE IF NOT EXISTS `{database}`")
            cur.close()
        finally:
            conn.close()
    with connection() as conn:
        cur = conn.cursor()
        cur.execute('''CREATE TABLE IF NOT EXISTS users (
            id INT AUTO_INCREMENT PRIMARY KEY,
            username VARCHAR(80) NOT NULL UNIQUE,
            password_hash VARCHAR(255) NOT NULL,
            role VARCHAR(30) NOT NULL DEFAULT 'admin',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS customers (
            id INT AUTO_INCREMENT PRIMARY KEY,
            customer_id VARCHAR(100) NOT NULL UNIQUE,
            gender VARCHAR(30), senior_citizen INT, partner VARCHAR(20), dependents VARCHAR(20),
            tenure INT, phone_service VARCHAR(30), multiple_lines VARCHAR(40), service_type VARCHAR(40),
            online_security VARCHAR(30), online_backup VARCHAR(30), device_protection VARCHAR(30), tech_support VARCHAR(30),
            streaming_tv VARCHAR(30), streaming_movies VARCHAR(30), contract_type VARCHAR(40), paperless_billing VARCHAR(20),
            payment_method VARCHAR(50), monthly_charges DECIMAL(12,2), total_charges DECIMAL(12,2),
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS predictions (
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
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS retention_actions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            customer_id VARCHAR(100) NOT NULL,
            action VARCHAR(255) NOT NULL,
            notes TEXT,
            status VARCHAR(30) NOT NULL DEFAULT 'Planned',
            outcome VARCHAR(20) NOT NULL DEFAULT 'Pending',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS customer_snapshots (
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
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS model_versions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            model_version VARCHAR(80) NOT NULL UNIQUE,
            metrics_json LONGTEXT NOT NULL,
            registered_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )''')
        cur.execute('''CREATE TABLE IF NOT EXISTS model_evaluations (
            id BIGINT AUTO_INCREMENT PRIMARY KEY,
            model_version VARCHAR(80) NOT NULL,
            labeled_predictions INT NOT NULL,
            metrics_json LONGTEXT NOT NULL,
            drift_json LONGTEXT NOT NULL,
            evaluated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            INDEX idx_model_evaluation_version (model_version),
            INDEX idx_model_evaluation_date (evaluated_at)
        )''')
        cur.execute("SHOW COLUMNS FROM predictions LIKE 'model_version'")
        if cur.fetchone() is None:
            cur.execute("ALTER TABLE predictions ADD COLUMN model_version VARCHAR(80) NOT NULL DEFAULT 'legacy'")
            cur.execute('CREATE INDEX idx_prediction_model ON predictions(model_version)')
        cur.execute("SHOW COLUMNS FROM predictions LIKE 'actual_churn'")
        if cur.fetchone() is None:
            cur.execute('ALTER TABLE predictions ADD COLUMN actual_churn TINYINT NULL')
        cur.execute("SHOW COLUMNS FROM retention_actions LIKE 'outcome'")
        if cur.fetchone() is None:
            cur.execute("ALTER TABLE retention_actions ADD COLUMN outcome VARCHAR(20) NOT NULL DEFAULT 'Pending'")
        cur.execute('SELECT id FROM users WHERE username=%s', (username,))
        if cur.fetchone() is None:
            cur.execute('INSERT INTO users(username,password_hash,role) VALUES(%s,%s,%s)', (username, hash_password(password), 'admin'))
        conn.commit(); cur.close()


def db_status():
    try:
        with connection() as conn:
            return {'ok': conn.is_connected(), 'message': 'MySQL connected'}
    except Exception as exc:
        return {'ok': False, 'message': str(exc)}


def authenticate(username, password, verify):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM users WHERE username=%s LIMIT 1', (username,))
        row = cur.fetchone(); cur.close()
    return row if row and verify(password, row['password_hash']) else None


CUSTOMER_COLUMNS = (
    'customer_id', 'gender', 'senior_citizen', 'partner', 'dependents',
    'tenure', 'phone_service', 'multiple_lines', 'service_type',
    'online_security', 'online_backup', 'device_protection', 'tech_support',
    'streaming_tv', 'streaming_movies', 'contract_type', 'paperless_billing',
    'payment_method', 'monthly_charges', 'total_charges',
)
BATCH_WRITE_SIZE = 500


def _upsert_customers(cursor, customers):
    placeholders = ','.join(['%s'] * len(CUSTOMER_COLUMNS))
    updates = ','.join(f'{column}=VALUES({column})' for column in CUSTOMER_COLUMNS[1:])
    sql = (
        f'INSERT INTO customers({",".join(CUSTOMER_COLUMNS)}) '
        f'VALUES({placeholders}) ON DUPLICATE KEY UPDATE {updates}'
    )
    values = [[customer.get(column) for column in CUSTOMER_COLUMNS] for customer in customers]
    cursor.executemany(sql, values)


def save_customer(data):
    with connection() as conn:
        cur = conn.cursor()
        try:
            _upsert_customers(cur, [data])
            conn.commit()
        finally:
            cur.close()


def save_batch_predictions(customers, predictions):
    if len(customers) != len(predictions):
        raise ValueError('Customer and prediction batches must have matching lengths.')
    if not customers:
        return

    with connection() as conn:
        cur = conn.cursor()
        try:
            for start in range(0, len(customers), BATCH_WRITE_SIZE):
                customer_batch = customers[start:start + BATCH_WRITE_SIZE]
                prediction_batch = predictions[start:start + BATCH_WRITE_SIZE]
                _upsert_customers(cur, customer_batch)
                cur.executemany(
                    '''INSERT INTO predictions
                    (customer_id,churn_probability,risk_level,recommendation,model_version)
                    VALUES(%s,%s,%s,%s,%s)''',
                    prediction_batch,
                )
            conn.commit()
        finally:
            cur.close()



def list_customers(q='', limit=100):
    sql = 'SELECT * FROM customers WHERE 1=1'
    params = []
    if q:
        sql += ' AND customer_id LIKE %s'
        params.append(f'%{q}%')
    sql += ' ORDER BY updated_at DESC LIMIT %s'
    params.append(limit)
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute(sql, params)
        rows = cur.fetchall()
        cur.close()
        return rows


def get_customer(customer_id):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM customers WHERE customer_id=%s LIMIT 1', (customer_id,))
        row = cur.fetchone()
        cur.close()
        return row


def latest_prediction(customer_id):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM predictions WHERE customer_id=%s ORDER BY created_at DESC LIMIT 1', (customer_id,))
        row = cur.fetchone()
        cur.close()
        return row

def prediction_history(customer_id, limit=30):
    with connection() as conn:
        cur=conn.cursor(dictionary=True)
        cur.execute('SELECT id, customer_id, churn_probability, risk_level, recommendation, created_at FROM predictions WHERE customer_id=%s ORDER BY created_at ASC LIMIT %s',(customer_id, limit))
        rows=cur.fetchall(); cur.close(); return rows

def save_prediction(customer_id, probability, risk, recommendation, model_version='legacy'):
    with connection() as conn:
        cur=conn.cursor()
        cur.execute('INSERT INTO predictions(customer_id,churn_probability,risk_level,recommendation,model_version) VALUES(%s,%s,%s,%s,%s)', (customer_id, probability, risk, recommendation, model_version))
        conn.commit(); new_id=cur.lastrowid; cur.close(); return new_id


def recent_predictions(limit=50):
    with connection() as conn:
        cur=conn.cursor(dictionary=True)
        cur.execute('SELECT * FROM predictions ORDER BY created_at DESC LIMIT %s', (limit,))
        rows=cur.fetchall(); cur.close(); return rows


def search_predictions(q='', risk='', limit=100):
    sql='SELECT * FROM predictions WHERE 1=1'; params=[]
    if q:
        sql+=' AND customer_id LIKE %s'; params.append(f'%{q}%')
    if risk:
        sql+=' AND risk_level=%s'; params.append(risk)
    sql+=' ORDER BY created_at DESC LIMIT %s'; params.append(limit)
    with connection() as conn:
        cur=conn.cursor(dictionary=True); cur.execute(sql, params); rows=cur.fetchall(); cur.close(); return rows


def prediction_stats():
    with connection() as conn:
        cur=conn.cursor(dictionary=True)
        cur.execute("SELECT COUNT(*) total, SUM(risk_level='HIGH') high_risk, SUM(risk_level='MEDIUM') medium_risk, SUM(risk_level='LOW') low_risk, AVG(churn_probability) avg_probability FROM predictions")
        row=cur.fetchone(); cur.close(); return row


def save_retention_action(customer_id, action, notes, status='Planned'):
    with connection() as conn:
        cur=conn.cursor(); cur.execute('INSERT INTO retention_actions(customer_id,action,notes,status) VALUES(%s,%s,%s,%s)', (customer_id,action,notes,status)); conn.commit(); cur.close()


def recent_actions(limit=50):
    with connection() as conn:
        cur=conn.cursor(dictionary=True); cur.execute('SELECT * FROM retention_actions ORDER BY created_at DESC LIMIT %s',(limit,)); rows=cur.fetchall(); cur.close(); return rows


def update_retention_outcome(action_id, outcome):
    with connection() as conn:
        cur = conn.cursor()
        cur.execute(
            'UPDATE retention_actions SET outcome=%s WHERE id=%s',
            (outcome, action_id),
        )
        updated = cur.rowcount == 1
        if not updated:
            cur.execute('SELECT id FROM retention_actions WHERE id=%s', (action_id,))
            updated = cur.fetchone() is not None
        conn.commit()
        cur.close()
        return updated


def retention_performance():
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT a.action, COUNT(*) AS actions,
            SUM(a.outcome='Retained') AS retained,
            SUM(a.outcome='Churned') AS churned,
            SUM(CASE WHEN a.outcome IN ('Retained','Churned') THEN 1 ELSE 0 END) AS measured,
            0 AS estimated_monthly_charge_proxy
            FROM retention_actions a
            GROUP BY a.action ORDER BY actions DESC''')
        rows = cur.fetchall()
        cur.execute('''SELECT a.action, a.customer_id,
            MAX(COALESCE(c.monthly_charges,0)) AS monthly_charges
            FROM retention_actions a
            LEFT JOIN customers c ON c.customer_id=a.customer_id
            WHERE a.outcome='Retained'
            GROUP BY a.action, a.customer_id''')
        retained_customers = cur.fetchall()
        cur.close()
    charge_by_action = {}
    for customer in retained_customers:
        action = customer['action']
        charge_by_action[action] = charge_by_action.get(action, 0.0) + float(
            customer['monthly_charges'] or 0
        )
    for row in rows:
        row['estimated_monthly_charge_proxy'] = round(
            charge_by_action.get(row['action'], 0.0), 2
        )
    return rows


def retention_estimated_charge_proxy():
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT COALESCE(SUM(c.monthly_charges),0) AS estimate
            FROM customers c
            JOIN (
                SELECT DISTINCT customer_id
                FROM retention_actions
                WHERE outcome='Retained'
            ) retained ON retained.customer_id=c.customer_id''')
        row = cur.fetchone()
        cur.close()
        return float((row or {}).get('estimate') or 0)


def import_customer_snapshots(rows, source='uploaded'):
    if not rows:
        return 0
    with connection() as conn:
        cur = conn.cursor()
        cur.executemany('''INSERT INTO customer_snapshots
            (customer_id,snapshot_month,monthly_charges,churned,contract_type,tenure,source)
            VALUES (%s,%s,%s,%s,%s,%s,%s)
            ON DUPLICATE KEY UPDATE monthly_charges=VALUES(monthly_charges),
            churned=VALUES(churned),contract_type=VALUES(contract_type),
            tenure=VALUES(tenure),source=VALUES(source)''',
            [(
                row['customer_id'], row['snapshot_month'], row['monthly_charges'],
                row['churned'], row['contract_type'], row['tenure'], source,
            ) for row in rows])
        for row in rows:
            if row['churned'] is not None:
                cur.execute('''UPDATE predictions SET actual_churn=%s
                WHERE customer_id=%s AND created_at >= %s
                AND created_at < DATE_ADD(%s, INTERVAL 1 MONTH)''',
                (row['churned'], row['customer_id'], row['snapshot_month'], row['snapshot_month']))
        conn.commit()
        cur.close()
    return len(rows)


def snapshot_monthly_trends():
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT DATE_FORMAT(snapshot_month, '%Y-%m') AS month,
            COUNT(*) AS customers, SUM(churned=1) AS churned, COUNT(churned) AS known_outcomes,
            AVG(churned) AS churn_rate, SUM(monthly_charges) AS monthly_revenue,
            SUM(CASE WHEN churned=1 THEN monthly_charges ELSE 0 END) AS churned_revenue
            FROM customer_snapshots GROUP BY snapshot_month ORDER BY snapshot_month''')
        rows = cur.fetchall()
        cur.close()
        return rows


def saved_customer_risk(limit=100):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT c.customer_id,p.churn_probability,p.risk_level
            FROM customers c JOIN predictions p ON p.id=(
                SELECT MAX(p2.id) FROM predictions p2 WHERE p2.customer_id=c.customer_id
            )
            ORDER BY p.churn_probability DESC,p.id DESC LIMIT %s''', (limit,))
        rows = cur.fetchall()
        cur.close()
        return rows


def register_model_version(model_version, metrics):
    with connection() as conn:
        cur = conn.cursor()
        cur.execute('''INSERT INTO model_versions(model_version,metrics_json)
            VALUES(%s,%s) ON DUPLICATE KEY UPDATE metrics_json=VALUES(metrics_json)''',
            (model_version, json.dumps(metrics)))
        conn.commit()
        cur.close()


def model_version_history(limit=20):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT model_version,metrics_json,registered_at
            FROM model_versions ORDER BY registered_at DESC LIMIT %s''', (limit,))
        rows = cur.fetchall()
        cur.close()
    for row in rows:
        row['metrics'] = json.loads(row.pop('metrics_json'))
    return rows


def labeled_predictions(limit=5000):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT churn_probability,actual_churn,model_version
            FROM predictions WHERE actual_churn IS NOT NULL
            ORDER BY created_at DESC LIMIT %s''', (limit,))
        rows = cur.fetchall()
        cur.close()
        return rows


def record_monitoring_evaluation(report):
    with connection() as conn:
        cur = conn.cursor()
        performance_rows = report.get('performance_by_version', [])
        if not performance_rows:
            performance_rows = [{
                'model_version': report.get('current_model_version', 'unknown'),
                'labeled_customers': 0,
            }]
        for performance in performance_rows:
            cur.execute('''INSERT INTO model_evaluations
                (model_version,labeled_predictions,metrics_json,drift_json)
                VALUES(%s,%s,%s,%s)''', (
                    performance['model_version'],
                    performance['labeled_customers'],
                    json.dumps(performance),
                    json.dumps(report.get('drift', [])),
                ))
        conn.commit()
        cur.close()


def monitoring_evaluation_history(limit=30):
    with connection() as conn:
        cur = conn.cursor(dictionary=True)
        cur.execute('''SELECT model_version,labeled_predictions,metrics_json,drift_json,evaluated_at
            FROM model_evaluations ORDER BY evaluated_at DESC LIMIT %s''', (limit,))
        rows = cur.fetchall()
        cur.close()
    for row in rows:
        row['metrics'] = json.loads(row.pop('metrics_json'))
        row['drift'] = json.loads(row.pop('drift_json'))
    return rows


if __name__ == '__main__':
    ensure_database()
    print('Database schema initialized.')
