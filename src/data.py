# src/data.py
import pandas as pd
import yfinance as yf

def load_tickers(path: str = "tickers.txt") -> list[str]:
    tickers = []
    with open(path, "r") as f:
        for line in f:
            t = line.strip().upper()
            if t and not t.startswith("#"):
                tickers.append(t)
    return sorted(list(dict.fromkeys(tickers)))

def download_adj_close(tickers: list[str], start: str = "2010-01-01") -> pd.DataFrame:
    if len(tickers) == 0:
        raise ValueError("No tickers provided.")
    df = yf.download(
        tickers,
        start=start,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True
    )
    # yfinance returns different shapes for single vs multi ticker
    if isinstance(df.columns, pd.MultiIndex):
        adj = df.xs("Adj Close", axis=1, level=1)
    else:
        adj = df[["Adj Close"]].rename(columns={"Adj Close": tickers[0]})
    adj = adj.dropna(how="all").sort_index()
    return adj
