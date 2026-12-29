import pandas as pd

from quantalpha.features.factors import (
    liquidity,
    ma_deviation,
    momentum,
    reversal,
    volatility,
    volume_ratio,
)


class FactorEngine:
    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        calendar = pd.DatetimeIndex(df["date"].unique()).sort_values()

        frames: list[pd.DataFrame] = []

        for symbol, group in df.groupby("symbol"):
            group = (
                group.set_index("date")
                .reindex(calendar)
                .rename_axis("date")
                .reset_index()
            )

            group["symbol"] = symbol

            frames.append(self._compute_symbol(group))

        return (
            pd.concat(frames, ignore_index=True)
            .sort_values(["date", "symbol"])
            .reset_index(drop=True)
        )

    def _compute_symbol(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        df = df.sort_values("date").copy()

        prices = df["adj_close"]
        volume = df["volume"]

        # Corporate-action-adjusted open
        adjustment = df["adj_close"] / df["close"]
        df["adj_open"] = df["open"] * adjustment

        # Daily historical returns
        df["return_1d"] = prices.pct_change(fill_method=None)

        # Momentum and reversal
        df["momentum_20d"] = momentum(prices, 20)
        df["momentum_60d"] = momentum(prices, 60)
        df["reversal_5d"] = reversal(prices, 5)

        # Volatility
        df["volatility_20d"] = volatility(prices, 20)

        # Liquidity and volume
        df["liquidity_20d"] = liquidity(df["close"], volume, 20)
        df["volume_ratio"] = volume_ratio(volume, 20)

        # Moving-average deviation
        df["ma_deviation"] = ma_deviation(prices, 20)

        return df
