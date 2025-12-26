# src/portfolio.py
from dataclasses import dataclass
import pandas as pd
import numpy as np
from .costs import CostModel

@dataclass
class PortfolioState:
    cash: float
    shares: pd.Series  # index=ticker, values=shares

def equal_weight_targets(tickers: list[str], portfolio_value: float) -> pd.Series:
    if len(tickers) == 0:
        return pd.Series(dtype=float)
    w = 1.0 / len(tickers)
    return pd.Series({t: w * portfolio_value for t in tickers}, dtype=float)

def portfolio_value(state: PortfolioState, prices: pd.Series) -> float:
    prices = prices.reindex(state.shares.index).astype(float)
    return float(state.cash + (state.shares * prices).sum())

def rebalance(state: PortfolioState, prices: pd.Series, target_notional: pd.Series, cost_model: CostModel):
    # trade universe = current + target
    universe = sorted(set(state.shares.index) | set(target_notional.index))
    px = prices.reindex(universe)

    if px.isna().any():
        return state, {"skipped": True, "traded_notional": 0.0, "costs": 0.0}

    cur_sh = state.shares.reindex(universe).fillna(0.0)
    tgt_not = target_notional.reindex(universe).fillna(0.0)

    desired_sh = (tgt_not / px).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    delta_sh = desired_sh - cur_sh

    traded_notional = float((delta_sh.abs() * px).sum())
    costs = float(cost_model.cost(traded_notional))

    cash_change = float(-(delta_sh * px).sum())  # buy reduces cash, sell increases
    new_cash = state.cash + cash_change - costs

    new_state = PortfolioState(cash=new_cash, shares=desired_sh)
    return new_state, {"skipped": False, "traded_notional": traded_notional, "costs": costs}
