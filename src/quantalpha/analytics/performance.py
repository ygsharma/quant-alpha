import math

import numpy as np
import pandas as pd

from quantalpha.analytics.metrics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    drawdown,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    win_rate,
)


class PerformanceAnalyzer:
    def __init__(
        self,
        initial_capital: float = 100_000.0,
        periods: int = 252,
    ) -> None:
        if not math.isfinite(initial_capital) or initial_capital <= 0:
            raise ValueError("Invalid initial capital")

        if periods < 1:
            raise ValueError("Invalid annualization periods")

        self.initial_capital = initial_capital
        self.periods = periods

    def summarize(
        self,
        results: pd.DataFrame,
    ) -> pd.Series:
        self._validate(results)

        returns = results["net_return"]
        nav = results["nav"]

        cagr = annualized_return(returns, self.periods)

        mdd = maximum_drawdown(nav, self.initial_capital)

        rebalances = results.loc[results["is_rebalance"] & ~results["is_liquidation"]]

        gross_pnl = float(results["gross_pnl"].sum())
        net_pnl = float(results["net_pnl"].sum())

        costs = float(results["transaction_cost"].sum())

        return pd.Series(
            {
                "initial_capital": self.initial_capital,
                "final_nav": float(nav.iloc[-1]),
                "total_return": total_return(returns),
                "cagr": cagr,
                "annualized_volatility": annualized_volatility(returns, self.periods),
                "sharpe_ratio": sharpe_ratio(returns, self.periods),
                "sortino_ratio": sortino_ratio(returns, self.periods),
                "maximum_drawdown": mdd,
                "calmar_ratio": calmar_ratio(cagr, mdd),
                "win_rate": win_rate(returns),
                "best_day": float(returns.max()),
                "worst_day": float(returns.min()),
                "gross_pnl": gross_pnl,
                "net_pnl": net_pnl,
                "transaction_costs": costs,
                "cost_to_gross_pnl": (costs / gross_pnl if gross_pnl > 0 else math.nan),
                "average_rebalance_turnover": float(
                    rebalances["turnover"].iloc[1:].mean()
                ),
                "annualized_turnover": (
                    float(results["turnover"].sum()) * self.periods / len(results)
                ),
                "trading_sessions": len(results),
            },
            name="performance",
        )

    def drawdowns(
        self,
        results: pd.DataFrame,
    ) -> pd.Series:
        return drawdown(
            results["nav"],
            self.initial_capital,
        )

    def rolling_sharpe(
        self,
        returns: pd.Series,
        window: int = 63,
    ) -> pd.Series:
        if window < 2:
            raise ValueError("Window must be at least two")

        mean = returns.rolling(window).mean()
        std = returns.rolling(window).std()

        ratio = (mean / std.replace(0.0, np.nan)) * math.sqrt(self.periods)

        return ratio.rename("rolling_sharpe")

    def monthly_returns(
        self,
        returns: pd.Series,
    ) -> pd.Series:
        calendar = pd.DatetimeIndex(returns.index)

        monthly = (1.0 + returns).groupby(calendar.to_period("M")).prod() - 1.0

        return monthly.rename("monthly_return")

    @staticmethod
    def _validate(results: pd.DataFrame) -> None:
        required = [
            "nav",
            "net_return",
            "gross_pnl",
            "net_pnl",
            "transaction_cost",
            "turnover",
            "is_rebalance",
            "is_liquidation",
        ]

        if results.empty:
            raise ValueError("Empty backtest results")

        missing = set(required) - set(results.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        returns = results["net_return"].to_numpy(dtype=float)

        nav = results["nav"].to_numpy(dtype=float)

        if not np.isfinite(returns).all():
            raise ValueError("Invalid returns")

        if (returns <= -1.0).any():
            raise ValueError("Returns must exceed -100%")

        if not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid portfolio NAV")
