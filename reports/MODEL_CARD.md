# Model card: card payment fraud detection

| | |
|---|---|
| **Purpose** | Score each card transaction for fraud risk, and raise an alert for review above a cut-off |
| **Model** | XGBoost classifier, 578 trees, depth 4 |
| **Baseline** | Logistic regression with class weights |
| **Data** | ULB / Worldline credit card fraud dataset: 283,726 transactions over 48 hours, 473 frauds (0.167%) |
| **Split** | By time: first 60% train, next 20% validation (early stopping and cut-off), last 20% test |
| **Inputs** | V1 to V28 (anonymised by the publisher), log of amount, hour of day |
| **Output** | Fraud score from 0 to 1; alert if the score is 0.40 or higher |
| **Cut-off** | Chosen on the validation set to minimise cost: 3 euros per alert reviewed, amount lost plus 20 euros per missed fraud (assumptions) |

## Performance on the test set (56,746 transactions, 74 frauds)

| Measure | Logistic regression | XGBoost |
|---|---|---|
| PR-AUC | 0.746 | 0.795 |
| ROC-AUC | 0.983 | 0.974 |
| Frauds in the top 57 alerts (0.1% of transactions) | 51 | 55 |

| XGBoost at cut-off 0.40 | |
|---|---|
| Alerts | 63 (0.11% of transactions) |
| Frauds caught / missed | 56 / 18 |
| Recall | 75.7% (95% interval 65% to 84%) |
| Precision | 88.9% (7 false alarms) |
| Fraud amount caught | 5,089 of 7,728 euros (66%) |
| Cost | 3,187 euros, against 9,208 with no model |

## Known weaknesses

- Only 74 frauds in the test set, so every figure has a wide margin.
- 15 of the 18 missed frauds scored under 0.01. The model does not see them at all, so a lower cut-off would not help.
- The three largest missed frauds account for 2,089 of the 2,638 euros missed.
- Two days of data from 2013. No evidence on how the model holds up over time.
- Features are anonymised, so individual alerts cannot be explained in business terms.
- Cost figures are assumptions.

## Not for

Use on live payments. This is a study on one public dataset.
