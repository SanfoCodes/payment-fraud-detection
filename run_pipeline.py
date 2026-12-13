"""Run the whole project: data -> models -> cut-off -> test results -> reports.

    python run_pipeline.py
"""
import json

import numpy as np
import pandas as pd

from src import config, data, features, metrics, models, plots

THRESHOLDS = np.round(np.concatenate([np.arange(0.01, 0.10, 0.01), np.arange(0.10, 1.00, 0.05)]), 2)


def main():
    config.REPORTS.mkdir(exist_ok=True)

    # 1. Data, split by time
    df = data.load()
    train, valid, test = data.split(df)
    X_train, X_valid, X_test = features.build(train), features.build(valid), features.build(test)
    y_train, y_valid, y_test = train["fraud"].to_numpy(), valid["fraud"].to_numpy(), test["fraud"].to_numpy()
    results = {"data": data.summary(df), "split": {}}
    for name, part in [("train", train), ("validation", valid), ("test", test)]:
        results["split"][name] = {"transactions": int(len(part)), "frauds": int(part["fraud"].sum()), "fraud_amount": round(float(part.loc[part["fraud"] == 1, "Amount"].sum()), 2)}
    print(json.dumps({k: results[k] for k in ["data", "split"]}, indent=2))

    plots.class_balance(int((df["fraud"] == 0).sum()), int(df["fraud"].sum()), "01_class_balance.png")
    by_hour = train.assign(hour=X_train["hour"]).groupby("hour")["fraud"].agg(transactions="size", fraud_rate="mean")
    plots.fraud_rate_by_hour(by_hour, "02_fraud_rate_by_hour.png")
    plots.amount_distribution(train.loc[train["fraud"] == 0, "Amount"], train.loc[train["fraud"] == 1, "Amount"], "03_amount_distribution.png")

    # 2. Why accuracy is the wrong measure: a "model" that never flags anything
    results["never_flag_accuracy_test"] = round(float((y_test == 0).mean()), 5)

    # 3. Baseline and main model
    logistic = models.fit_logistic(X_train, y_train)
    xgb = models.fit_xgboost(X_train, y_train, X_valid, y_valid)
    score_valid = xgb.predict_proba(X_valid)[:, 1]
    scores = {"logistic_regression": logistic.predict_proba(X_test)[:, 1], "xgboost": xgb.predict_proba(X_test)[:, 1]}
    results["trees_used"] = int(xgb.best_iteration + 1)
    results["ranking_test"] = {name: metrics.ranking(y_test, s) for name, s in scores.items()}
    results["ranking_train"] = {"xgboost": metrics.ranking(y_train, xgb.predict_proba(X_train)[:, 1])}
    results["top_alerts_test"] = {name: metrics.top_alerts(y_test, s, config.ALERT_BUDGET) for name, s in scores.items()}
    plots.precision_recall(y_test, [("XGBoost", scores["xgboost"]), ("Logistic regression", scores["logistic_regression"])], "04_precision_recall.png")

    # 4. Three ways to handle the imbalance, compared on the validation set
    ratio = float((y_train == 0).sum() / (y_train == 1).sum())
    X_under, y_under = models.undersample(X_train, y_train)
    variants = {
        "no adjustment": xgb,
        "class weights": models.fit_xgboost(X_train, y_train, X_valid, y_valid, scale_pos_weight=ratio),
        "undersampling (20 genuine per fraud)": models.fit_xgboost(X_under, y_under, X_valid, y_valid),
    }
    imbalance = pd.DataFrame(
        [{"approach": name, **metrics.ranking(y_valid, m.predict_proba(X_valid)[:, 1]), **{f"test_{k}": v for k, v in metrics.ranking(y_test, m.predict_proba(X_test)[:, 1]).items()}} for name, m in variants.items()]
    )
    imbalance.to_csv(config.REPORTS / "imbalance_comparison.csv", index=False)
    results["genuine_per_fraud_in_training"] = round(ratio, 0)

    # 5. Choose the cut-off on the validation set, by cost
    chosen = metrics.best_threshold(y_valid, score_valid, valid["Amount"], THRESHOLDS)
    plots.cost_by_threshold(metrics.cost_curve(y_valid, score_valid, valid["Amount"], THRESHOLDS), chosen, "05_cost_by_threshold.png")
    results["chosen_threshold"] = chosen

    # 6. Final results on the test set
    amount_test = test["Amount"].to_numpy()
    final = metrics.at_threshold(y_test, scores["xgboost"], amount_test, chosen)
    final["transactions"] = int(len(test))
    final["false_alarms_per_fraud_caught"] = round(final["false_alarms"] / max(1, final["frauds_caught"]), 2)
    final["share_of_fraud_amount_caught"] = round(final["fraud_amount_caught"] / (final["fraud_amount_caught"] + final["fraud_amount_missed"]), 4)
    final["recall_95_interval"] = metrics.recall_interval(final["frauds_caught"], final["frauds_caught"] + final["frauds_missed"])
    results["test_at_chosen_threshold"] = final
    results["test_at_default_0.5"] = metrics.at_threshold(y_test, scores["xgboost"], amount_test, 0.5)
    results["logistic_test_at_0.5"] = metrics.at_threshold(y_test, scores["logistic_regression"], amount_test, 0.5)
    no_model = float((amount_test[y_test == 1] + config.CHARGEBACK_FEE).sum())
    review_all = float(len(test) * config.REVIEW_COST)
    results["cost_test"] = {"no_model": round(no_model, 2), "review_everything": round(review_all, 2), "model": final["cost"]}
    metrics.alert_table(y_test, scores["xgboost"], amount_test, [0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90]).to_csv(config.REPORTS / "threshold_table_test.csv", index=False)
    plots.outcome_bars(final, "06_outcomes_at_cutoff.png")
    plots.cost_comparison({"No fraud model": no_model, "Logistic regression\n(cut-off 0.5)": results["logistic_test_at_0.5"]["cost"], "XGBoost\n(cost-based cut-off)": final["cost"]}, "07_cost_comparison.png")

    # 7. What the model relies on
    gain = xgb.get_booster().get_score(importance_type="total_gain")
    table = pd.DataFrame({"feature": list(gain), "gain": list(gain.values())}).sort_values("gain", ascending=False)
    table["share_of_gain"] = table["gain"] / table["gain"].sum()
    table[["feature", "share_of_gain"]].to_csv(config.REPORTS / "feature_importance.csv", index=False)
    plots.importance(table, "08_feature_importance.png")

    # 8. The frauds that got through, for review
    missed = test[(scores["xgboost"] < chosen) & (y_test == 1)].assign(score=scores["xgboost"][(scores["xgboost"] < chosen) & (y_test == 1)])
    missed[["Time", "Amount", "score"]].sort_values("Amount", ascending=False).to_csv(config.REPORTS / "missed_frauds_test.csv", index=False)

    with open(config.REPORTS / "metrics.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k not in ("data", "split")}, indent=2))
    print(imbalance.to_string(index=False))


if __name__ == "__main__":
    main()
