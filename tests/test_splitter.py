import pandas as pd

from quantalpha.validation.splitter import ChronologicalSplitter


def test_chronological_split() -> None:
    dates = pd.bdate_range("2025-01-06", periods=20)

    df = pd.DataFrame({"date": dates})

    splitter = ChronologicalSplitter(dates, horizon=5)

    result = splitter.split(
        df,
        start_date=str(dates[0].date()),
        end_date=str(dates[9].date()),
        purge=False,
    )

    assert len(result) == 10


def test_label_purging() -> None:
    dates = pd.bdate_range("2025-01-06", periods=20)

    df = pd.DataFrame({"date": dates})

    splitter = ChronologicalSplitter(dates, horizon=5)

    result = splitter.split(
        df,
        start_date=str(dates[0].date()),
        end_date=str(dates[9].date()),
        purge=True,
    )

    assert len(result) == 4
    assert result["date"].max() == dates[3]
