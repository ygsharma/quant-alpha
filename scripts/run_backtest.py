import logging
from pathlib import Path

import pandas as pd
import yaml

from quantalpha.backtesting.engine import BacktestEngine
from quantalpha.data.loader import DataLoader
from quantalpha.portfolio.validator import PortfolioValidator

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    with Path("configs/backtest.yaml").open() as file:
        config = yaml.safe_load(file)

    with Path("configs/portfolio.yaml").open() as file:
        portfolio_config = yaml.safe_load(file)

    # 1. Load market data and target weights
    market_data = DataLoader().load()

    weights = DataLoader("data/processed/portfolio_weights.parquet").load()

    # 2. Restrict to validation period
    start = pd.Timestamp(config["research"]["start_date"])
    end = pd.Timestamp(config["research"]["end_date"])

    market_data = market_data.loc[market_data["date"].between(start, end)].copy()

    weights = weights.loc[weights["execution_date"].between(start, end)].copy()

    PortfolioValidator().validate(
        weights,
        gross_exposure=portfolio_config["portfolio"]["gross_exposure"],
    )

    # 3. Run backtest
    engine = BacktestEngine(**config["backtest"])

    results = engine.run(market_data, weights)

    # 4. Save results
    loader = DataLoader("data/processed/backtest_results.parquet")

    loader.save(results)

    initial_capital = engine.initial_capital
    final_nav = float(results["nav"].iloc[-1])

    total_return = final_nav / initial_capital - 1

    logger.info("Initial capital: $%.2f", initial_capital)
    logger.info("Final NAV: $%.2f", final_nav)
    logger.info("Total return: %.2f%%", total_return * 100)
    logger.info(
        "Total transaction costs: $%.2f",
        results["transaction_cost"].sum(),
    )
    logger.info("Trading sessions: %s", len(results))
    logger.info("Saved results to %s", loader.path)


if __name__ == "__main__":
    main()
