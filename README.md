# Payment Fraud Detection

A model that scores card payments for fraud, and a cut-off that decides which ones are stopped for review, chosen by what fraud and false alarms actually cost.

This is the central problem for a data scientist on a risk or fraud team at a payments company, a money transfer service or a card issuer. The project covers what makes fraud different from an ordinary classification task: fraud is extremely rare, the test has to be later in time than the training, accuracy is meaningless, and the real output is not a score but a decision about how many alerts to raise.

## Contents

1. [The business problem](#the-business-problem)
2. [Results at a glance](#results-at-a-glance)
3. [Data](#data)
4. [Approach](#approach)
5. [Results in detail](#results-in-detail)
6. [Limitations](#limitations)
7. [How to run it](#how-to-run-it)
8. [Repository layout](#repository-layout)
9. [What I would do next](#what-i-would-do-next)

## The business problem

Every payment a company processes is either approved in a fraction of a second or held back. Both mistakes cost money:

- **Missed fraud.** The company usually refunds the customer and loses the amount, plus a chargeback fee and handling time.
- **False alarm.** A genuine customer's payment is blocked or delayed. An analyst spends time on it, the customer is annoyed, and some of them stop using the service.

A fraud model therefore has two jobs. First, **rank** transactions so that fraud sits at the top. Second, support a **decision**: where to draw the line between "approve" and "review".

Three things make this harder than it sounds:

| Challenge | Why it matters | Where it is handled here |
|---|---|---|
| Fraud is very rare | A model that never flags anything is 99.8% accurate and useless | Precision, recall and PR-AUC instead of accuracy |
| The future is not the past | A model is always used on transactions made after it was trained | Split by time, not at random |
| Review capacity is limited | A team can only look at so many alerts a day | Results for the top 0.1% of transactions; cut-off chosen by cost |

**The question for this project:** score each transaction for fraud, and choose a cut-off for review that keeps the total cost of fraud and false alarms as low as possible.

## Results at a glance

All figures are from the test set: the **latest 20% of transactions** (56,746, of which 74 are fraud), which the model never saw and which all happened after the training data.

| | Logistic regression (baseline) | XGBoost (final) |
|---|---|---|
| PR-AUC (higher is better) | 0.746 | **0.795** |
| Frauds among the 57 highest-scoring transactions | 51 | **55** |

At the chosen cut-off, the final model:

- **Raises 63 alerts out of 56,746 transactions** (about 1 in 900).
- **Catches 56 of the 74 frauds (76%)**, with **7 false alarms**. Nearly 9 in 10 alerts are real fraud.
- **Stops 5,089 of the 7,728 euros of fraud (66%)**. The share by value is lower than the share by count because three of the missed frauds were large.
- **Cuts total cost by 65%**: 3,187 euros against 9,208 with no fraud model, under the cost assumptions below.

Other findings:

- **A model with a badly chosen cut-off can cost more than no model.** The baseline at the default cut-off of 0.5 catches 91% of frauds but raises 2,613 false alarms, and its review cost outweighs the fraud it stops (10,163 euros against 9,208).
- **Handling the class imbalance made no real difference.** Class weights and undersampling both scored slightly below the plain model.
- **The frauds the model misses, it misses completely.** 15 of the 18 scored under 0.01, so lowering the cut-off would not catch them. They need new information, not a new threshold.
- **With only 74 frauds in the test set, the margin is wide.** The 95% interval for the share of frauds caught is 65% to 84%.

## Data

Real card transactions by European cardholders over two days in September 2013, published by the Université Libre de Bruxelles with the payment company Worldline. After removing exact duplicates there are **283,726 transactions, 473 of them fraud (0.167%)**. The pipeline downloads the file on first run. Details are in [`data/README.md`](data/README.md).

![Class balance](reports/figures/01_class_balance.png)

To protect customers, the publisher transformed 28 of the columns with PCA and named them V1 to V28. Only the time and the amount are in plain form. This has a real consequence: the model can be evaluated properly, but its alerts cannot be explained in business terms (see Limitations).

Two things the plain columns show (training data only):

![Fraud rate by hour](reports/figures/02_fraud_rate_by_hour.png)

The fraud rate is far higher in the quiet hours: about 1.5% in the busiest fraud hour against 0.2% overall. Genuine activity drops overnight and fraud does not.

![Amounts](reports/figures/03_amount_distribution.png)

Fraud is not mainly large payments. About half of the frauds are for 10 euros or less. Across the whole dataset the median fraud is 9.82 euros, against 22.00 for genuine payments. Small test payments to check that a stolen card works are a known pattern.

## Approach

### 1. Split by time

The transactions are sorted by time, then:

| Part | Share | Transactions | Frauds | Used for |
|---|---|---|---|---|
| Train | first 60% | 170,235 | 342 | Fitting the models |
| Validation | next 20% | 56,745 | 57 | Early stopping, choosing the cut-off |
| Test | last 20% | 56,746 | 74 | Final results, used once |

A random split would let the model train on transactions that happened after the ones it is tested on. That flatters the result, especially for fraud, where the same fraud ring often makes a burst of similar transactions close together.

### 2. Features

V1 to V28 are used as they are. Two features are built from the plain columns: the log of the amount (amounts run from 0 to over 25,000 euros with most under 100) and the hour of the day.

### 3. Measures

Accuracy is not used. A model that never flags anything scores 99.87% on the test set.

- **Recall**: of all frauds, what share did we catch?
- **Precision**: of all alerts, what share were fraud?
- **PR-AUC**: precision and recall summarised across every possible cut-off. It is the standard measure for rare events. ROC-AUC is reported but not relied on, because with this few frauds it stays high even when most alerts are false.
- **Top alerts**: if the team reviews only the highest-scoring 0.1% of transactions, how many are fraud?
- **Fraud amount caught**: recall in euros.

### 4. Two models

- **Logistic regression** with class weights: the simple baseline.
- **XGBoost**: gradient boosted trees, with early stopping on the validation set. It can pick up combinations of features that a linear model cannot.

### 5. Does the imbalance need special handling?

There are 497 genuine transactions for every fraud in the training data. Three common approaches were compared on the validation set: do nothing, weight each fraud more heavily, or throw away most of the genuine transactions (undersampling).

### 6. A cut-off chosen by cost

The model gives a score from 0 to 1. The cut-off turns it into a decision. Each cut-off is priced on the validation set as:

```
cost = alerts x 3 euros                      (an analyst's review and the customer contact)
     + for each missed fraud: amount + 20    (the loss, plus chargeback fee and handling)
```

The 3 and 20 euro figures are **assumptions**, set in `src/config.py`. A real team would use its own numbers. The cut-off with the lowest cost is then applied, unchanged, to the test set.

## Results in detail

### Ranking

![Precision and recall](reports/figures/04_precision_recall.png)

| Test set | Logistic regression | XGBoost |
|---|---|---|
| PR-AUC | 0.746 | 0.795 |
| ROC-AUC | 0.983 | 0.974 |
| Top 57 alerts: frauds found | 51 (89%) | 55 (96%) |

The two measures disagree, and that is worth understanding. Logistic regression has the higher ROC-AUC, but XGBoost is better where it matters: at the top of the list, where alerts are actually raised. XGBoost makes no false alarms at all until it has found half of the frauds. ROC-AUC rewards ranking across all 56,746 transactions, almost all of which no one will ever review.

Both curves fall off a cliff at about 80% recall. Beyond that point, each extra fraud caught costs a large number of false alarms. Roughly a fifth of the frauds in this data look like genuine transactions to both models.

### Class imbalance

| Approach (XGBoost) | PR-AUC, validation | PR-AUC, test |
|---|---|---|
| No adjustment | **0.778** | **0.795** |
| Class weights | 0.771 | 0.780 |
| Undersampling (20 genuine per fraud) | 0.770 | 0.774 |

The differences are small and the plain model is at least as good. Boosted trees with enough data handle rare classes without help. Rebalancing also distorts the scores, so that they no longer behave like probabilities, which the baseline result below shows clearly.

### The cut-off

![Cost by cut-off](reports/figures/05_cost_by_threshold.png)

The lowest cost on the validation set is at a cut-off of **0.40**. The curve is almost flat from 0.05 to 0.8: the model gives nearly every transaction a score close to 0 or close to 1, so the exact cut-off matters little. It only goes wrong at the extremes.

The trade-off on the test set:

| Cut-off | Alerts | Frauds caught | False alarms | Recall | Precision |
|---|---|---|---|---|---|
| 0.02 | 110 | 59 | 51 | 80% | 54% |
| 0.10 | 83 | 58 | 25 | 78% | 70% |
| 0.20 | 73 | 58 | 15 | 78% | 79% |
| **0.40 (chosen)** | **63** | **56** | **7** | **76%** | **89%** |
| 0.70 | 57 | 55 | 2 | 74% | 96% |
| 0.90 | 48 | 47 | 1 | 64% | 98% |

Going from 0.40 down to 0.02 catches 3 more frauds at the price of 44 more false alarms.

### Final result

![Outcomes](reports/figures/06_outcomes_at_cutoff.png)

![Cost comparison](reports/figures/07_cost_comparison.png)

| Test set | No fraud model | Logistic regression at 0.5 | XGBoost at 0.40 |
|---|---|---|---|
| Alerts | 0 | 2,680 | 63 |
| Frauds caught | 0 | 67 | 56 |
| False alarms | 0 | 2,613 | 7 |
| Cost (euros) | 9,208 | 10,163 | **3,187** |

The baseline at 0.5 catches more fraud than the final model, and still costs more than having no model. Class weights push its scores up, so 0.5 no longer means "50% likely", and it flags 1 transaction in 21. This is why the cut-off is a business decision and not a default.

### The frauds that got through

The 18 missed frauds are listed in [`reports/missed_frauds_test.csv`](reports/missed_frauds_test.csv).

- 15 of the 18 have a score below 0.01. To the model they look entirely genuine.
- The three largest (1,097, 634 and 358 euros) make up 2,089 of the 2,638 euros lost.

No cut-off fixes this. Catching them would need information this dataset does not have, such as the card's recent history.

### What the model relies on

![Feature importance](reports/figures/08_feature_importance.png)

V17 alone accounts for about half of the model's total gain, followed by V10 (14%), V4 and V14. Because the features are anonymised, this is where the explanation stops.

## Limitations

- **Few frauds in the test set.** 74 frauds means each one moves recall by more than a percentage point. The 76% could plausibly be anywhere from 65% to 84%.
- **Two days of data, from 2013.** Fraud changes as fraudsters adapt. A model like this is retrained often and watched closely; this data cannot show how fast it would decay.
- **The model overfits the training data** (training PR-AUC is 1.00 against 0.795 on test). Test performance is still good, but stronger regularisation is worth trying.
- **The validation set does two jobs**: early stopping and choosing the cut-off. With more data these would be separate.
- **Anonymised features.** An analyst reviewing an alert needs a reason, and "V17 is low" is not one. With real features, I would add reason codes for each alert.
- **No card or customer ID**, so no behavioural features (spending speed, new merchant, distance from the last transaction). In real systems these are usually the strongest signals.
- **Cost figures are assumptions.** The method carries over; the chosen cut-off would change with real costs.
- **Labels arrive late in real life.** Here every label is known. In production, fraud is confirmed days or weeks later, which complicates both training and monitoring.
- **Each transaction is scored on its own.** Real systems combine a model with rules, and decide per customer as well as per transaction.

## How to run it

Requires Python 3.10 or later.

```bash
git clone https://github.com/SanfoCodes/payment-fraud-detection.git
cd payment-fraud-detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python run_pipeline.py           # downloads about 100 MB on first run, then takes under a minute
python -m pytest -q              # 9 tests
```

The pipeline rewrites everything under `reports/`.

## Repository layout

```
payment-fraud-detection/
├── run_pipeline.py            Runs everything, start to finish
├── src/
│   ├── config.py              Paths, split shares, cost assumptions, random seed
│   ├── data.py                Download, remove duplicates, split by time
│   ├── features.py            Log amount and hour of day
│   ├── models.py              Logistic regression, XGBoost, undersampling
│   ├── metrics.py             PR-AUC, results at a cut-off, cost, top alerts, recall interval
│   └── plots.py               All figures
├── tests/test_project.py      Checks on the building blocks
├── data/README.md             Source, column guide, cleaning decisions
└── reports/
    ├── metrics.json           Every number quoted in this README
    ├── threshold_table_test.csv
    ├── imbalance_comparison.csv
    ├── feature_importance.csv
    ├── missed_frauds_test.csv
    ├── MODEL_CARD.md
    └── figures/
```

## What I would do next

1. **Behavioural features**, on a dataset with card IDs: number and value of transactions in the last hour and day, new merchant, time since the last transaction.
2. **Test over a longer period**, retraining each week and tracking how quickly performance drops without retraining.
3. **Weight frauds by amount** in training, since the cost of a miss depends on its size.
4. **Calibrate the scores**, so a score of 0.3 means a 30% chance of fraud, and the cost-based cut-off can be set per transaction (a 1,000 euro payment deserves a lower cut-off than a 5 euro one).
5. **Add an anomaly detector** alongside the model, for fraud patterns that have no labelled examples yet.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Matplotlib, pytest.
