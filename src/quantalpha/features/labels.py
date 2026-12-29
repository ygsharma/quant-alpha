import pandas as pd


class LabelGenerator:
    def __init__(self, horizon: int = 5) -> None:
        if horizon < 1:
            raise ValueError("Horizon must be positive")

        self.horizon = horizon

    def generate(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.sort_values(["symbol", "date"]).copy()

        grouped = df.groupby("symbol")["adj_open"]

        entry_price = grouped.shift(-1)
        exit_price = grouped.shift(-(self.horizon + 1))

        column = f"forward_return_{self.horizon}d"

        df[column] = exit_price / entry_price - 1.0

        return df.sort_values(["date", "symbol"]).reset_index(drop=True)
