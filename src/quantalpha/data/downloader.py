import logging

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


class DataDownloader:
    def __init__(
        self,
        start_date: str,
        end_date: str,
    ) -> None:
        self.start_date = start_date
        self.end_date = end_date

    def download_symbol(self, symbol: str) -> pd.DataFrame:
        raw_data = yf.download(
            tickers=symbol,
            start=self.start_date,
            end=self.end_date,
            interval="1d",
            auto_adjust=False,
            multi_level_index=False,
            progress=False,
        )

        if raw_data is None or raw_data.empty:
            raise ValueError(f"No data available for {symbol}")

        df: pd.DataFrame = pd.DataFrame(raw_data)
        df = df.reset_index()

        df.columns = [str(col).lower().replace(" ", "_") for col in df.columns]

        df["symbol"] = symbol

        columns = [
            "date",
            "symbol",
            "open",
            "high",
            "low",
            "close",
            "adj_close",
            "volume",
        ]

        return df[columns].copy()

    def download(self, symbols: list[str]) -> pd.DataFrame:
        if not symbols:
            raise ValueError("Stock universe cannot be empty")

        frames: list[pd.DataFrame] = []

        for symbol in symbols:
            logger.info("Downloading %s", symbol)
            frames.append(self.download_symbol(symbol))

        return (
            pd.concat(frames, ignore_index=True)
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )
