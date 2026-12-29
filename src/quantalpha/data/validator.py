import numpy as np
import pandas as pd


class DataValidator:
    REQUIRED_COLUMNS = [
        "date",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "adj_close",
        "volume",
    ]

    PRICE_COLUMNS = [
        "open",
        "high",
        "low",
        "close",
        "adj_close",
    ]

    def validate(self, df: pd.DataFrame) -> None:
        if df.empty:
            raise ValueError("Dataset is empty")

        self._validate_columns(df)
        self._validate_missing_values(df)
        self._validate_duplicates(df)
        self._validate_prices(df)
        self._validate_volume(df)

    def _validate_columns(self, df: pd.DataFrame) -> None:
        missing = set(self.REQUIRED_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

    def _validate_missing_values(self, df: pd.DataFrame) -> None:
        if df[self.REQUIRED_COLUMNS].isna().any().any():
            raise ValueError("Dataset contains missing values")

    def _validate_duplicates(self, df: pd.DataFrame) -> None:
        if df.duplicated(subset=["date", "symbol"]).any():
            raise ValueError("Duplicate date-symbol records")

    def _validate_prices(self, df: pd.DataFrame) -> None:
        prices = df[self.PRICE_COLUMNS]

        if not np.isfinite(prices.to_numpy()).all():
            raise ValueError("Non-finite prices detected")

        if (prices <= 0).any().any():
            raise ValueError("Non-positive prices detected")

        if (df["high"] < df[["open", "close", "low"]].max(axis=1)).any():
            raise ValueError("Invalid high price")

        if (df["low"] > df[["open", "close", "high"]].min(axis=1)).any():
            raise ValueError("Invalid low price")

    def _validate_volume(self, df: pd.DataFrame) -> None:
        if not np.isfinite(df["volume"].to_numpy()).all():
            raise ValueError("Non-finite volume detected")

        if (df["volume"] < 0).any():
            raise ValueError("Negative trading volume")
