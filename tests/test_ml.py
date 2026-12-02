import numpy as np
import pandas as pd
import pytest

from app.ml import (
    benchmark_baselines,
    clean_data,
    predict_customers,
    risk_ranking_metrics,
    validate_dataset,
)


def test_clean_data_normalizes_labels_and_drops_invalid_targets():
    raw = pd.DataFrame({
        'CustomerID': ['A', 'B', 'C'],
        'Tenure': ['12', '24', '36'],
        'Churn': [' YES ', 'No', 'Unknown'],
    })

    cleaned = clean_data(raw)

    assert cleaned['CustomerID'].tolist() == ['A', 'B']
    assert cleaned['Churn'].tolist() == [1, 0]
    assert cleaned['Tenure'].tolist() == [12, 24]


def test_baselines_report_held_out_metrics():
    def features(size, offset=0):
        return pd.DataFrame({
            'Tenure': np.arange(size) + offset,
            'ContractType': ['monthly', 'annual'] * (size // 2),
        })

    y_tune = pd.Series([0] * 36 + [1] * 12)
    y_val = pd.Series([0] * 9 + [1] * 3)
    y_train = pd.Series([0] * 45 + [1] * 15)
    y_test = pd.Series([0] * 15 + [1] * 5)

    results = benchmark_baselines(
        features(48), y_tune,
        features(12, 100), y_val,
        features(60, 200), y_train,
        features(20, 300), y_test,
    )

    assert set(results) == {'Logistic Regression', 'Majority Class'}
    for metrics in results.values():
        assert 0 <= metrics['PR-AUC'] <= 1
        assert 0 <= metrics['ROC-AUC'] <= 1
        assert 0 <= metrics['F1'] <= 1
        assert 0.30 <= metrics['Threshold'] <= 0.70
    assert results['Majority Class']['Threshold'] == 0.50
    assert results['Majority Class']['Recall'] == 0


def test_dataset_validation_flags_invalid_schema_and_negative_charges():
    missing_columns = validate_dataset(pd.DataFrame({'Churn': ['Yes', 'No']}))
    assert not missing_columns['valid']
    assert any('CustomerID' in issue for issue in missing_columns['issues'])

    report = validate_dataset(pd.DataFrame({
        'CustomerID': ['A', 'B', 'C', 'D'],
        'MonthlyCharges': [10, 20, -1, 40],
        'Churn': ['Yes', 'No', 'Yes', 'No'],
    }))
    assert not report['valid']
    assert any('negative' in issue for issue in report['issues'])


def test_risk_ranking_reports_top_decile_lift():
    metrics = risk_ranking_metrics(
        [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
        [0.99, 0.98, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2],
    )
    assert metrics['top_customers'] == 1
    assert metrics['top_group_churn_rate'] == 1
    assert metrics['lift'] == 5


def test_batch_prediction_scores_rows_together_and_validates_probabilities():
    class FixedProbabilityModel:
        def predict_proba(self, features):
            return np.array([[0.2, 0.8], [0.7, 0.3]])

    customers = [
        {'Tenure': 2, 'MonthlyCharges': 40, 'TotalCharges': 80},
        {'Tenure': 24, 'MonthlyCharges': 60, 'TotalCharges': 1440},
    ]

    assert predict_customers(FixedProbabilityModel(), customers) == [0.8, 0.3]
    assert predict_customers(FixedProbabilityModel(), []) == []

    class InvalidProbabilityModel:
        def predict_proba(self, features):
            return np.array([[0.0, np.nan]] * len(features))

    with pytest.raises(ValueError, match='invalid probability'):
        predict_customers(InvalidProbabilityModel(), customers)
