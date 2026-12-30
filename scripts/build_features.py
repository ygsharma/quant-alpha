import logging
from pathlib import Path

import numpy as np
import yaml

from quantalpha.data.loader import DataLoader
from quantalpha.data.validator import DataValidator
from quantalpha.features.engine import FactorEngine
from quantalpha.features.labels import LabelGenerator
from quantalpha.features.normalizer import FeatureNormalizer

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    with Path("configs/features.yaml").open() as file:
        config = yaml.safe_load(file)

    features: list[str] = config["features"]
    horizon: int = config["labels"]["horizon"]

    # 1. Load and validate raw market data
    df = DataLoader().load()
    DataValidator().validate(df)

    logger.info("Raw observations: %s", len(df))

    # 2. Compute factors
    df = FactorEngine().compute(df)

    # 3. Generate labels before removing any rows
    horizons: list[int] = config["labels"]["horizons"]

    for h in horizons:
        df = LabelGenerator(h).generate(df)

    # 4. Remove invalid or unavailable features
    df[features] = df[features].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    df = df.dropna(subset=features).copy()

    # 5. Normalize using only eligible stocks
    if config["normalization"]["enabled"]:
        df = FeatureNormalizer().normalize(df, features)

    # 6. Save the processed dataset
    loader = DataLoader("data/processed/research_data.parquet")

    loader.save(df)

    label = f"forward_return_{horizon}d"

    logger.info("Processed observations: %s", len(df))
    logger.info("Total symbols: %s", df["symbol"].nunique())
    logger.info("Total factors: %s", len(features))
    logger.info("Available labels: %s", df[label].count())
    logger.info("Start date: %s", df["date"].min())
    logger.info("End date: %s", df["date"].max())
    logger.info("Saved to: %s", loader.path)


if __name__ == "__main__":
    main()
