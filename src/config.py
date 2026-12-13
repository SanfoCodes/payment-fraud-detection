"""Settings shared by every step."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DATA_FILE = RAW / "creditcard.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# A public copy of the dataset. The original is on Kaggle (see data/README.md).
SOURCE = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"

SEED = 42

# Split by time, not at random: train on the earliest transactions, test on the latest.
TRAIN_SHARE = 0.60
VALID_SHARE = 0.20   # the last 20% is the test set

# Cost assumptions used to choose the alert cut-off (euros). These are assumptions, stated openly.
REVIEW_COST = 3.0        # cost of an analyst checking one alert, including the customer contact
CHARGEBACK_FEE = 20.0    # fixed fee and handling cost on top of the lost amount when fraud gets through

# A fraud team can only review so many alerts. Used for the "top alerts" measures.
ALERT_BUDGET = 0.001     # the 0.1% of transactions the model is most worried about
