# run_backtest.py
import matplotlib.pyplot as plt
from src.data import load_tickers, download_adj_close
from src.signal import compute_12_1_momentum, monthly_top_n_from_signal
from src.backtest import run_backtest
from src.costs import CostModel
from src.metrics import summary

def main():
    tickers = load_tickers("tickers.txt")
    print(f"Loaded {len(tickers)} tickers: {tickers}")

    prices = download_adj_close(tickers, start="2010-01-01")
    prices = prices.dropna(how="all")

    # Signal
    mom = compute_12_1_momentum(prices, lookback=252, skip=21)
    picks = monthly_top_n_from_signal(mom, top_n=min(10, len(tickers)))

    # OPTIONAL: regime filter using SPY
    use_regime = True
    spy = None
    if use_regime:
        spy_df = download_adj_close(["SPY"], start="2010-01-01")
        spy = spy_df["SPY"]

    # Backtest
    cost_model = CostModel(commission_bps=0.0, slippage_bps=20.0)
    equity, rebal = run_backtest(
        prices=prices,
        monthly_picks=picks,
        start_cash=5000.0,
        cost_model=cost_model,
        use_regime_filter=use_regime,
        spy_prices=spy,
        spy_sma_window=200,
        risk_off_exposure=0.5,
        execute_next_day=True
    )

    print("Performance:", summary(equity["value"]))
    print("\nLast 5 rebalances:\n", rebal.tail())

    # Plot
    equity["value"].plot(title="Momentum Portfolio Equity Curve")
    plt.show()

    equity["drawdown"].plot(title="Drawdown")
    plt.show()

if __name__ == "__main__":
    main()
