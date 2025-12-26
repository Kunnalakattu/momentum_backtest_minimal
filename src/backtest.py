# src/backtest.py
import numpy as np
import pandas as pd

from .portfolio import PortfolioState, equal_weight_targets, rebalance, portfolio_value
from .costs import CostModel
from .signal import month_end_dates


def run_backtest(
    prices: pd.DataFrame,
    monthly_picks: pd.DataFrame,     # columns: [date, ticker, score] (top N each month)
    start_cash: float = 10_000.0,
    cost_model: CostModel | None = None,

    # Regime filter
    use_regime_filter: bool = False,
    spy_prices: pd.Series | None = None,
    spy_sma_window: int = 200,
    risk_off_exposure: float = 0.5,  # <--- KEY FIX: partial exposure instead of going 100% cash

    # Execution realism
    execute_next_day: bool = True,   # trades on next trading day's close (reduces look-ahead)
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Monthly rebalance backtest for a cross-sectional momentum strategy.

    Parameters
    ----------
    prices : DataFrame
        Daily Adj Close prices. index = dates, columns = tickers.
    monthly_picks : DataFrame
        Must contain monthly picks with columns: date, ticker, score.
        Typically produced by monthly_top_n_from_signal().
    start_cash : float
        Starting capital.
    cost_model : CostModel
        Trading cost model (bps on traded notional).
    use_regime_filter : bool
        If True, uses SPY 200D SMA trend filter to scale exposure.
    spy_prices : Series
        Daily SPY Adj Close (aligned to prices index via reindex/ffill).
    risk_off_exposure : float
        Exposure multiplier when risk_off. Example: 0.5 means half invested, half cash.
    execute_next_day : bool
        If True, computes signals at rebalance date d, but executes trades at next day close.

    Returns
    -------
    equity : DataFrame
        Daily portfolio equity with columns [value, cash, n_holdings, peak, drawdown].
    rebal : DataFrame
        Rebalance log with costs, turnover, exposure, holdings.
    """
    if cost_model is None:
        cost_model = CostModel(slippage_bps=20.0)

    prices = prices.sort_index().copy()
    days = prices.index
    rebal_dates = month_end_dates(days)

    # Map date -> list of tickers (sorted by score desc)
    monthly_picks = monthly_picks.copy()
    monthly_picks["date"] = pd.to_datetime(monthly_picks["date"])

    picks_by_date: dict[pd.Timestamp, list[str]] = {}
    for d, g in monthly_picks.groupby("date"):
        picks_by_date[pd.Timestamp(d)] = (
            g.sort_values("score", ascending=False)["ticker"].astype(str).tolist()
        )

    # Regime series
    if use_regime_filter:
        if spy_prices is None:
            raise ValueError("use_regime_filter=True requires spy_prices (daily SPY Adj Close).")
        spy = spy_prices.reindex(days).ffill()
        spy_sma = spy.rolling(spy_sma_window).mean()

        if not (0.0 <= risk_off_exposure <= 1.0):
            raise ValueError("risk_off_exposure must be between 0 and 1.")

    # Portfolio state
    state = PortfolioState(cash=start_cash, shares=pd.Series(dtype=float))

    eq_rows = []
    rb_rows = []

    # Main loop
    for i, d in enumerate(days):
        px_today = prices.loc[d]

        # Rebalance on month-end
        if d in rebal_dates:
            # Signal date = d (month-end), execution date depends on execute_next_day
            if execute_next_day:
                if i >= len(days) - 1:
                    # Can't execute on next day if we're at the end
                    exec_day = d
                else:
                    exec_day = days[i + 1]
            else:
                exec_day = d

            px_exec = prices.loc[exec_day]

            # Current PV computed at execution prices (conservative for rebal sizing)
            pv_before = (
                portfolio_value(state, px_exec.reindex(state.shares.index))
                if len(state.shares)
                else state.cash
            )

            # Determine risk regime
            risk_on = True
            exposure = 1.0

            if use_regime_filter:
                if pd.isna(spy_sma.loc[d]) or spy.loc[d] < spy_sma.loc[d]:
                    risk_on = False
                    exposure = float(risk_off_exposure)

            # --- KEY FIX ---
            # Always keep picks; scale notional by exposure instead of going to 0 holdings.
            picks = picks_by_date.get(d, [])

            # Ensure tickers exist and are priced at execution time
            picks = [t for t in picks if t in prices.columns and pd.notna(px_exec.get(t, np.nan))]

            # Target notional scaled by exposure
            target_notional = equal_weight_targets(picks, pv_before * exposure)

            # Execute trades
            state, info = rebalance(state, px_exec, target_notional, cost_model)

            pv_after = (
                portfolio_value(state, px_exec.reindex(state.shares.index))
                if len(state.shares)
                else state.cash
            )

            turnover = info["traded_notional"] / pv_before if pv_before > 0 else 0.0
            holdings = state.shares[state.shares > 0].index.tolist()

            rb_rows.append({
                "signal_date": d,
                "exec_date": exec_day,
                "pv_before": pv_before,
                "pv_after": pv_after,
                "n_holdings": len(holdings),
                "holdings": ",".join(holdings),
                "traded_notional": info["traded_notional"],
                "costs": info["costs"],
                "turnover": turnover,
                "skipped": info.get("skipped", False),
                "risk_on": risk_on,
                "exposure": exposure,
            })

        # Daily mark-to-market (using today's prices)
        pv = (
            portfolio_value(state, px_today.reindex(state.shares.index))
            if len(state.shares)
            else state.cash
        )

        eq_rows.append({
            "date": d,
            "value": pv,
            "cash": state.cash,
            "n_holdings": int((state.shares > 0).sum()) if len(state.shares) else 0,
        })

    equity = pd.DataFrame(eq_rows).set_index("date")
    equity["peak"] = equity["value"].cummax()
    equity["drawdown"] = equity["value"] / equity["peak"] - 1.0

    rebal = pd.DataFrame(rb_rows)
    if not rebal.empty:
        rebal = rebal.set_index("signal_date")

    return equity, rebal
