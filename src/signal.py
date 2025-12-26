# src/signal.py
import numpy as np
import pandas as pd

def compute_12_1_momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """
    Momentum score = (P[t-skip] / P[t-lookback]) - 1
    Uses daily prices; output daily score table.
    """
    p1 = prices.shift(skip)
    p0 = prices.shift(lookback)
    mom = (p1 / p0) - 1.0
    return mom

def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(1, index=index)
    return s.resample("M").last().index.intersection(index)

def monthly_top_n_from_signal(signal: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    """
    signal: daily momentum scores (date x ticker).
    returns: long df with columns [date, ticker, score] for month-ends only, top N each month.
    """
    rebal_dates = month_end_dates(signal.index)
    rows = []
    for d in rebal_dates:
        scores = signal.loc[d].dropna()
        if scores.empty:
            continue
        top = scores.sort_values(ascending=False).head(top_n)
        for t, sc in top.items():
            rows.append({"date": d, "ticker": t, "score": float(sc)})
    return pd.DataFrame(rows)
