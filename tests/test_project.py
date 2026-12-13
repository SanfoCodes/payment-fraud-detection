"""Small checks on the building blocks. They use made-up data, so they run without the download."""
import numpy as np
import pandas as pd
import pytest

from src import config, data, features, metrics, models


@pytest.fixture
def transactions():
    rng = np.random.default_rng(0)
    n = 5000
    df = pd.DataFrame(rng.normal(size=(n, 28)), columns=features.V_COLUMNS)
    df["Time"] = np.sort(rng.uniform(0, 172800, n))
    df["Amount"] = rng.gamma(1.0, 80.0, n).round(2)
    df["fraud"] = (rng.uniform(size=n) < 0.02).astype(int)
    df.loc[df["fraud"] == 1, "V1"] -= 4.0   # give the frauds a signal to find
    return df


def test_split_is_in_time_order_and_keeps_every_row(transactions):
    train, valid, test = data.split(transactions)
    assert len(train) + len(valid) + len(test) == len(transactions)
    assert train["Time"].max() <= valid["Time"].min() <= valid["Time"].max() <= test["Time"].min()


def test_features_have_the_expected_columns_and_ranges(transactions):
    X = features.build(transactions)
    assert list(X.columns) == features.FEATURES
    assert X["hour"].between(0, 23).all()
    assert (X["log_amount"] >= 0).all()
    assert "fraud" not in X.columns and "Time" not in X.columns


def test_at_threshold_counts_add_up():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.1, 0.7, 0.2, 0.1, 0.1, 0.1])
    amount = np.array([100, 50, 30, 10, 10, 10, 10, 10])
    result = metrics.at_threshold(y, score, amount, 0.5)
    assert (result["alerts"], result["frauds_caught"], result["frauds_missed"], result["false_alarms"]) == (3, 2, 1, 1)
    assert result["recall"] == pytest.approx(2 / 3, abs=1e-3)
    assert result["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert result["fraud_amount_caught"] == 150 and result["fraud_amount_missed"] == 30


def test_cost_matches_a_hand_calculation():
    y = np.array([1, 1, 0, 0])
    score = np.array([0.9, 0.1, 0.8, 0.1])
    amount = np.array([100.0, 40.0, 10.0, 10.0])
    expected = 2 * config.REVIEW_COST + 40.0 + config.CHARGEBACK_FEE
    assert metrics.cost(y, score, amount, 0.5) == pytest.approx(expected)


def test_flagging_nothing_costs_every_fraud():
    y, amount = np.array([1, 0, 1]), np.array([10.0, 5.0, 20.0])
    assert metrics.cost(y, np.zeros(3), amount, 0.5) == pytest.approx(30.0 + 2 * config.CHARGEBACK_FEE)


def test_top_alerts_reviews_the_highest_scores():
    y = np.array([0] * 990 + [1] * 10)
    score = np.linspace(0, 1, 1000)
    result = metrics.top_alerts(y, score, 0.01)
    assert result["alerts_reviewed"] == 10 and result["frauds_found"] == 10


def test_recall_interval_contains_the_estimate_and_narrows_with_more_data():
    low, high = metrics.recall_interval(56, 74)
    assert low < 56 / 74 < high
    low_big, high_big = metrics.recall_interval(5600, 7400)
    assert (high_big - low_big) < (high - low)


def test_undersample_keeps_every_fraud(transactions):
    X, y = features.build(transactions), transactions["fraud"].to_numpy()
    X_small, y_small = models.undersample(X, y, genuine_per_fraud=5)
    assert y_small.sum() == y.sum()
    assert len(y_small) == y.sum() * 6


def test_models_find_an_obvious_signal(transactions):
    train, valid, test = data.split(transactions)
    X_train, X_valid, X_test = features.build(train), features.build(valid), features.build(test)
    model = models.fit_xgboost(X_train, train["fraud"].to_numpy(), X_valid, valid["fraud"].to_numpy())
    baseline = models.fit_logistic(X_train, train["fraud"].to_numpy())
    for fitted in (model, baseline):
        assert metrics.ranking(test["fraud"], fitted.predict_proba(X_test)[:, 1])["roc_auc"] > 0.9
