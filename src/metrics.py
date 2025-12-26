# src/metrics.py
import numpy as np
import pandas as pd

def summary(equity: pd.Series, freq: int = 252) -> dict:
    r = equity.pct_change().dropna()
    if r.empty:
        return {}

    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (freq / len(r)) - 1
    vol = r.std() * np.sqrt(freq)
    sharpe = (r.mean() * freq) / (r.std() * np.sqrt(freq)) if r.std() > 0 else np.nan

    peak = equity.cummax()
    dd = equity / peak - 1.0
    max_dd = dd.min()

    monthly = equity.resample("M").last().pct_change().dropna()

    return {
        "CAGR": float(cagr),
        "AnnVol": float(vol),
        "Sharpe": float(sharpe),
        "MaxDrawdown": float(max_dd),
        "WorstMonth": float(monthly.min()) if not monthly.empty else np.nan,
        "BestMonth": float(monthly.max()) if not monthly.empty else np.nan,
        "Months": int(monthly.shape[0]),
    }
