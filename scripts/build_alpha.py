import logging
from pathlib import Path

import pandas as pd
import yaml

from quantalpha.data.loader import DataLoader
from quantalpha.models.equal_weight import (
    EqualWeightAlphaModel,
)
from quantalpha.research.selection import FactorSelector

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    with Path("configs/alpha.yaml").open() as file:
        config = yaml.safe_load(file)

    with Path("configs/features.yaml").open() as file:
        feature_config = yaml.safe_load(file)

    factors: list[str] = feature_config["features"]
    label: str = config["research"]["label"]
    horizon: int = config["research"]["horizon"]

    df = DataLoader("data/processed/research_data.parquet").load()

    raw = DataLoader().load()

    # Construct the trading calendar
    calendar = pd.DatetimeIndex(raw["date"].unique()).sort_values()

    train_end = pd.Timestamp(config["periods"]["train_end"])

    # Purge training signals whose labels finish
    # after the training period.
    end_idx = calendar.searchsorted(train_end, side="right")

    last_signal_idx = end_idx - horizon - 2

    if last_signal_idx < 0:
        raise ValueError("Insufficient training history")

    last_signal_date = calendar[last_signal_idx]

    train = df.loc[df["date"] <= last_signal_date].copy()

    # Select factors exclusively on training data
    selector = FactorSelector(
        max_factors=config["model"]["max_factors"],
        min_abs_rank_ic=config["model"]["min_abs_rank_ic"],
        max_correlation=config["model"]["max_factor_correlation"],
    )

    selected = selector.select(
        train,
        factors=factors,
        label=label,
        min_assets=config["research"]["min_assets"],
    )

    logger.info("Selected factors: %s", selected)
    logger.info("Last training signal: %s", last_signal_date)

    # Freeze factor directions and generate alpha
    model = EqualWeightAlphaModel(selected)

    df["alpha"] = model.predict(df)

    # Higher alpha receives a higher percentile rank
    df["alpha_rank"] = df.groupby("date")["alpha"].rank(method="average", pct=True)

    # Store alpha scores
    loader = DataLoader("data/processed/alpha_data.parquet")

    loader.save(df)

    # Store selected factors for reproducibility
    artifact_path = Path("data/processed/alpha_model.yaml")

    with artifact_path.open("w") as file:
        yaml.safe_dump(
            {
                "model": "equal_weight",
                "factor_directions": selected,
                "train_end": str(train_end.date()),
                "last_training_signal": str(last_signal_date.date()),
                "label": label,
            },
            file,
            sort_keys=False,
        )

    logger.info("Alpha observations: %s", df["alpha"].count())
    logger.info("Saved alpha dataset: %s", loader.path)
    logger.info("Saved model configuration: %s", artifact_path)


if __name__ == "__main__":
    main()
