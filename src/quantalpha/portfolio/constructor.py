from typing import cast

import numpy as np
import pandas as pd


class LongShortPortfolio:
    def __init__(
        self,
        long_fraction: float = 0.20,
        short_fraction: float = 0.20,
        gross_exposure: float = 1.0,
        min_assets: int = 10,
    ) -> None:
        if not 0 < long_fraction <= 0.5:
            raise ValueError("Invalid long fraction")

        if not 0 < short_fraction <= 0.5:
            raise ValueError("Invalid short fraction")

        if gross_exposure <= 0:
            raise ValueError("Gross exposure must be positive")

        if min_assets < 2:
            raise ValueError("At least two assets required")

        self.long_fraction = long_fraction
        self.short_fraction = short_fraction
        self.gross_exposure = gross_exposure
        self.min_assets = min_assets

    def construct(
        self,
        df: pd.DataFrame,
        signal_column: str = "alpha",
    ) -> pd.DataFrame:
        if df["symbol"].duplicated().any():
            raise ValueError("Duplicate symbols")

        result = df[["symbol", signal_column]].copy()

        result["weight"] = 0.0

        eligible = result.loc[np.isfinite(result[signal_column])].copy()

        eligible = eligible.sort_values(
            [signal_column, "symbol"],
            ascending=[False, True],
        )

        n_assets = len(eligible)

        if n_assets < self.min_assets:
            raise ValueError("Insufficient eligible assets")

        if eligible[signal_column].nunique() < 2:
            raise ValueError("Constant alpha scores")

        n_long = int(n_assets * self.long_fraction)
        n_short = int(n_assets * self.short_fraction)

        if min(n_long, n_short) < 1:
            raise ValueError("Insufficient assets per side")

        long_symbols = eligible.head(n_long)["symbol"]
        short_symbols = eligible.tail(n_short)["symbol"]

        exposure_per_side = self.gross_exposure / 2

        result.loc[
            result["symbol"].isin(long_symbols),
            "weight",
        ] = exposure_per_side / n_long

        result.loc[
            result["symbol"].isin(short_symbols),
            "weight",
        ] = -exposure_per_side / n_short

        return result.reset_index(drop=True)

    def build(
        self,
        df: pd.DataFrame,
        schedule: pd.DataFrame,
        signal_column: str = "alpha",
    ) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []

        universe = sorted(df["symbol"].unique())

        for row in schedule.itertuples(index=False):
            daily = df.loc[df["date"] == row.signal_date].copy()

            daily = (
                daily.set_index("symbol")
                .reindex(universe)
                .rename_axis("symbol")
                .reset_index()
            )

            positions = self.construct(
                daily,
                signal_column,
            )

            positions["signal_date"] = cast(pd.Timestamp, row.signal_date)
            positions["execution_date"] = cast(pd.Timestamp, row.execution_date)

            frames.append(positions)

        if not frames:
            raise ValueError("No portfolios generated")

        return (
            pd.concat(frames, ignore_index=True)
            .sort_values(["execution_date", "symbol"])
            .reset_index(drop=True)
        )
