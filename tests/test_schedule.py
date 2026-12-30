import pandas as pd

from quantalpha.portfolio.schedule import RebalanceSchedule


def test_weekly_rebalance() -> None:
    dates = pd.bdate_range(
        "2025-01-06",
        periods=15,
    )

    result = RebalanceSchedule().generate(dates)

    assert len(result) == 2

    assert result["signal_date"].iloc[0] == (pd.Timestamp("2025-01-10"))

    assert result["execution_date"].iloc[0] == (pd.Timestamp("2025-01-13"))


def test_friday_holiday() -> None:
    dates = pd.bdate_range(
        "2025-01-06",
        periods=10,
    )

    dates = dates.drop(pd.Timestamp("2025-01-10"))

    result = RebalanceSchedule().generate(dates)

    assert result["signal_date"].iloc[0] == (pd.Timestamp("2025-01-09"))

    assert result["execution_date"].iloc[0] == (pd.Timestamp("2025-01-13"))
