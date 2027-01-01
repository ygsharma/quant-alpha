import math


class TransactionCostModel:
    def __init__(self, cost_bps: float = 10.0) -> None:
        if not math.isfinite(cost_bps) or cost_bps < 0:
            raise ValueError("Invalid transaction cost")

        self.cost_bps = cost_bps
        self.cost_rate = cost_bps / 10_000

    def calculate(self, traded_notional: float) -> float:
        if not math.isfinite(traded_notional) or traded_notional < 0:
            raise ValueError("Invalid traded notional")

        return traded_notional * self.cost_rate
