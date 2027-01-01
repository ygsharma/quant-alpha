import pandas as pd


class ChronologicalSplitter:
    def __init__(
        self,
        calendar: pd.DatetimeIndex,
        horizon: int = 5,
    ) -> None:
        if horizon < 1:
            raise ValueError("Horizon must be positive")

        self.calendar = calendar.unique().sort_values()
        self.horizon = horizon

    def split(
        self,
        df: pd.DataFrame,
        start_date: str,
        end_date: str,
        purge: bool = True,
    ) -> pd.DataFrame:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)

        if start > end:
            raise ValueError("Invalid date range")

        if purge:
            end_idx = self.calendar.searchsorted(end, side="right")

            last_signal_idx = end_idx - self.horizon - 2

            if last_signal_idx < 0:
                raise ValueError("Insufficient history")

            end = self.calendar[int(last_signal_idx)]

        return df.loc[df["date"].between(start, end)].copy()
