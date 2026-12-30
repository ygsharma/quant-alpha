import logging
from pathlib import Path

import pandas as pd
import yaml

from quantalpha.data.loader import DataLoader
from quantalpha.portfolio.constructor import LongShortPortfolio
from quantalpha.portfolio.schedule import RebalanceSchedule
from quantalpha.portfolio.validator import PortfolioValidator

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    with Path("configs/portfolio.yaml").open() as file:
        config = yaml.safe_load(file)

    # 1. Load data
    df = DataLoader("data/processed/alpha_data.parquet").load()

    raw = DataLoader().load()

    calendar = pd.DatetimeIndex(raw["date"].unique()).sort_values()

    # 2. Generate rebalancing schedule
    schedule = RebalanceSchedule(frequency=config["rebalancing"]["frequency"]).generate(
        calendar
    )

    start = pd.Timestamp(config["research"]["start_date"])
    end = pd.Timestamp(config["research"]["end_date"])

    schedule = schedule.loc[
        (schedule["signal_date"] >= start) & (schedule["execution_date"] <= end)
    ].reset_index(drop=True)

    # 3. Construct portfolio
    portfolio = LongShortPortfolio(**config["portfolio"])

    weights = portfolio.build(
        df,
        schedule,
        signal_column=config["research"]["signal_column"],
    )

    # 4. Validate target weights
    PortfolioValidator().validate(
        weights,
        gross_exposure=config["portfolio"]["gross_exposure"],
    )

    # 5. Store portfolio weights
    loader = DataLoader("data/processed/portfolio_weights.parquet")

    loader.save(weights)

    logger.info(
        "Rebalances: %s",
        weights["execution_date"].nunique(),
    )
    logger.info("Portfolio observations: %s", len(weights))
    logger.info("Portfolio weights saved to %s", loader.path)


if __name__ == "__main__":
    main()
