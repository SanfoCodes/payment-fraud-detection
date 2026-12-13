"""A simple baseline and the main model, plus three ways of dealing with how rare fraud is."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config


def fit_logistic(X, y):
    """Baseline. class_weight="balanced" makes each fraud count as much as hundreds of genuine rows."""
    model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    return model.fit(X, y)


def fit_xgboost(X, y, X_valid, y_valid, scale_pos_weight=1.0):
    """Gradient boosted trees. Stops adding trees when the validation score stops improving."""
    model = XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=config.SEED,
        n_jobs=2,
    )
    return model.fit(X, y, eval_set=[(X_valid, y_valid)], verbose=False)


def undersample(X, y, genuine_per_fraud=20):
    """Keep every fraud and a random sample of genuine rows."""
    rng = np.random.default_rng(config.SEED)
    fraud_rows = np.flatnonzero(y == 1)
    genuine_rows = np.flatnonzero(y == 0)
    keep = rng.choice(genuine_rows, size=min(len(genuine_rows), genuine_per_fraud * len(fraud_rows)), replace=False)
    rows = np.sort(np.concatenate([fraud_rows, keep]))
    return X.iloc[rows], y[rows]
