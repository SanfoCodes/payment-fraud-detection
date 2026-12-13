"""Download the transactions, remove exact duplicates, and split by time."""
import urllib.request

import pandas as pd

from . import config


def download():
    """Fetch the file once (about 100 MB). It is not stored in the repository."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    if not config.DATA_FILE.exists():
        print("Downloading the dataset (about 100 MB)...")
        urllib.request.urlretrieve(config.SOURCE, config.DATA_FILE)


def load() -> pd.DataFrame:
    """One row per card transaction, in time order."""
    download()
    df = pd.read_csv(config.DATA_FILE)
    df = df.rename(columns={"Class": "fraud"})
    df = df.drop_duplicates()   # the same row appearing twice adds no information and could sit on both sides of a split
    return df.sort_values("Time").reset_index(drop=True)


def split(df: pd.DataFrame):
    """Earliest 60% to train, next 20% to choose the cut-off, latest 20% to test.

    Fraud models are always used on transactions that happen after training,
    so the test has to be later in time than the training data.
    """
    n = len(df)
    a = int(n * config.TRAIN_SHARE)
    b = int(n * (config.TRAIN_SHARE + config.VALID_SHARE))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def summary(df: pd.DataFrame) -> dict:
    fraud = df[df["fraud"] == 1]
    return {
        "transactions": int(len(df)),
        "frauds": int(len(fraud)),
        "fraud_rate": round(float(df["fraud"].mean()), 5),
        "hours_covered": round(float(df["Time"].max() / 3600), 1),
        "total_amount": round(float(df["Amount"].sum()), 0),
        "fraud_amount": round(float(fraud["Amount"].sum()), 0),
        "median_amount_genuine": round(float(df.loc[df["fraud"] == 0, "Amount"].median()), 2),
        "median_amount_fraud": round(float(fraud["Amount"].median()), 2),
    }
