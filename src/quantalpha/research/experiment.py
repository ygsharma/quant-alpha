import numpy as np
import pandas as pd

from quantalpha.analytics.performance import PerformanceAnalyzer
from quantalpha.backtesting.engine import BacktestEngine
from quantalpha.portfolio.constructor import LongShortPortfolio
from quantalpha.portfolio.validator import PortfolioValidator
from quantalpha.research.ic import ICAnalyzer
from quantalpha.research.quantiles import QuantileAnalyzer


class ModelExperiment:
    def __init__(
        self,
        portfolio: LongShortPortfolio,
        backtest: BacktestEngine,
        min_assets: int = 10,
    ) -> None:
        self.portfolio = portfolio
        self.backtest = backtest
        self.min_assets = min_assets

    def evaluate_signal(
        self,
        df: pd.DataFrame,
        label: str = "forward_return_5d",
    ) -> pd.Series:
        analyzer = ICAnalyzer()

        pearson = analyzer.compute(
            df,
            factors=["alpha"],
            label=label,
            method="pearson",
            min_assets=self.min_assets,
        )

        rank = analyzer.compute(
            df,
            factors=["alpha"],
            label=label,
            method="spearman",
            min_assets=self.min_assets,
        )

        summary = analyzer.summarize(rank)

        quantiles = QuantileAnalyzer()

        quantile_returns = quantiles.compute(
            df,
            factor="alpha",
            label=label,
        )

        return pd.Series(
            {
                "mean_ic": float(pearson["alpha"].mean()),
                "mean_rank_ic": float(rank["alpha"].mean()),
                "rank_icir": float(summary["icir"].astype(float).iloc[0]),
                "positive_ic_ratio": float(
                    summary["positive_ic_ratio"].astype(float).iloc[0]
                ),
                "quantile_spread": float(quantiles.spread(quantile_returns).mean()),
            },
            dtype=float,
        )

    def evaluate_regression(
        self,
        df: pd.DataFrame,
        label: str = "forward_return_5d",
    ) -> pd.Series:
        valid = df[["alpha", label]].dropna()

        if valid.empty:
            raise ValueError("No valid predictions")

        errors = valid["alpha"].to_numpy(dtype=float) - valid[label].to_numpy(
            dtype=float
        )

        return pd.Series(
            {
                "rmse": float(np.sqrt(np.mean(errors**2))),
                "mae": float(np.mean(np.abs(errors))),
            },
            dtype=float,
        )

    def run_backtest(
        self,
        signals: pd.DataFrame,
        market_data: pd.DataFrame,
        schedule: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.Series]:
        weights = self.portfolio.build(
            signals,
            schedule,
            signal_column="alpha",
        )

        PortfolioValidator().validate(
            weights,
            gross_exposure=self.portfolio.gross_exposure,
        )

        results = self.backtest.run(
            market_data,
            weights,
        )

        analyzer = PerformanceAnalyzer(initial_capital=self.backtest.initial_capital)

        performance = analyzer.summarize(results)

        return results, performance
