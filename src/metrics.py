"""Measures a fraud team uses. Accuracy is deliberately not one of them."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config


def ranking(y, score) -> dict:
    return {
        "pr_auc": round(float(average_precision_score(y, score)), 4),
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
    }


def at_threshold(y, score, amount, threshold) -> dict:
    """What happens if every transaction scoring at or above the threshold is sent for review."""
    y, score, amount = np.asarray(y), np.asarray(score), np.asarray(amount)
    alert = score >= threshold
    caught = alert & (y == 1)
    missed = ~alert & (y == 1)
    false_alarm = alert & (y == 0)
    frauds = int((y == 1).sum())
    return {
        "threshold": round(float(threshold), 4),
        "alerts": int(alert.sum()),
        "alert_rate": round(float(alert.mean()), 5),
        "frauds_caught": int(caught.sum()),
        "frauds_missed": int(missed.sum()),
        "false_alarms": int(false_alarm.sum()),
        "recall": round(float(caught.sum() / frauds), 4) if frauds else 0.0,
        "precision": round(float(caught.sum() / alert.sum()), 4) if alert.sum() else 0.0,
        "fraud_amount_caught": round(float(amount[caught].sum()), 2),
        "fraud_amount_missed": round(float(amount[missed].sum()), 2),
        "cost": round(cost(y, score, amount, threshold), 2),
    }


def cost(y, score, amount, threshold) -> float:
    """Total cost in euros: every alert is reviewed, and every missed fraud loses its amount plus a fee."""
    y, score, amount = np.asarray(y), np.asarray(score), np.asarray(amount)
    alert = score >= threshold
    missed = ~alert & (y == 1)
    return float(alert.sum() * config.REVIEW_COST + (amount[missed] + config.CHARGEBACK_FEE).sum())


def cost_curve(y, score, amount, thresholds) -> pd.DataFrame:
    return pd.DataFrame({"threshold": thresholds, "cost": [cost(y, score, amount, t) for t in thresholds]})


def best_threshold(y, score, amount, thresholds) -> float:
    curve = cost_curve(y, score, amount, thresholds)
    return float(curve.loc[curve["cost"].idxmin(), "threshold"])


def top_alerts(y, score, share) -> dict:
    """If the team can only review the highest-scoring share of transactions, how good are those alerts?"""
    y, score = np.asarray(y), np.asarray(score)
    k = max(1, int(round(len(y) * share)))
    top = np.argsort(-score)[:k]
    return {
        "alerts_reviewed": k,
        "frauds_found": int(y[top].sum()),
        "precision": round(float(y[top].mean()), 4),
        "recall": round(float(y[top].sum() / y.sum()), 4),
    }


def alert_table(y, score, amount, thresholds) -> pd.DataFrame:
    """The trade-off a fraud manager chooses from: one row per cut-off."""
    return pd.DataFrame([at_threshold(y, score, amount, t) for t in thresholds])


def recall_interval(caught: int, frauds: int, z: float = 1.96) -> list:
    """95% Wilson interval for recall. With few frauds in the test set, the range is wide and worth showing."""
    p = caught / frauds
    centre = (p + z**2 / (2 * frauds)) / (1 + z**2 / frauds)
    half = z * np.sqrt(p * (1 - p) / frauds + z**2 / (4 * frauds**2)) / (1 + z**2 / frauds)
    return [round(float(centre - half), 3), round(float(centre + half), 3)]
