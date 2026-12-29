import logging
from pathlib import Path

import yaml

from quantalpha.data.downloader import DataDownloader
from quantalpha.data.loader import DataLoader
from quantalpha.data.validator import DataValidator

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    config_path = Path("configs/universe.yaml")

    with config_path.open() as file:
        config = yaml.safe_load(file)

    downloader = DataDownloader(
        start_date=config["start_date"],
        end_date=config["end_date"],
    )

    df = downloader.download(config["symbols"])

    validator = DataValidator()
    validator.validate(df)

    loader = DataLoader()
    loader.save(df)

    logger.info("Market data downloaded successfully")
    logger.info("Total observations: %s", len(df))
    logger.info("Total symbols: %s", df["symbol"].nunique())
    logger.info("Start date: %s", df["date"].min())
    logger.info("End date: %s", df["date"].max())
    logger.info("Saved to: %s", loader.path)


if __name__ == "__main__":
    main()
