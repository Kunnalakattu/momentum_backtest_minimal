# src/costs.py
from dataclasses import dataclass

@dataclass
class CostModel:
    commission_bps: float = 0.0
    slippage_bps: float = 20.0  # 0.20% per trade is conservative-retail

    def cost(self, traded_notional: float) -> float:
        return traded_notional * ((self.commission_bps + self.slippage_bps) / 10_000.0)
