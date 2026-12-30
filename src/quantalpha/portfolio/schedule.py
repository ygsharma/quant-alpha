import pandas as pd


class RebalanceSchedule:
    def __init__(self, frequency: str = "W-FRI") -> None:
        self.frequency = frequency

    def generate(
        self,
        dates: pd.DatetimeIndex,
    ) -> pd.DataFrame:
        calendar = dates.unique().sort_values()

        sessions = pd.Series(
            calendar,
            index=calendar,
        )

        signal_dates = sessions.resample(self.frequency).last().dropna()

        next_sessions = sessions.shift(-1)

        schedule = pd.DataFrame(
            {
                "signal_date": signal_dates.to_numpy(),
                "execution_date": next_sessions.reindex(
                    signal_dates.to_numpy()
                ).to_numpy(),
            }
        )

        return schedule.dropna(subset=["execution_date"]).reset_index(drop=True)
