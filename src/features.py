"""Model inputs.

V1 to V28 arrive already transformed by the bank (to hide customer details), so there is
little feature engineering to do. Two columns are in plain form and get a small amount of work.
"""
import numpy as np
import pandas as pd

V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLUMNS + ["log_amount", "hour"]


def build(df: pd.DataFrame) -> pd.DataFrame:
    X = df[V_COLUMNS].copy()
    # Amounts run from 0 to over 25,000 with most under 100. The log pulls the long tail in.
    X["log_amount"] = np.log1p(df["Amount"])
    # Time is seconds since the first transaction. Hour of the day lets the model learn
    # that the mix of fraud and genuine activity changes overnight.
    X["hour"] = (df["Time"] % 86400) // 3600
    return X
