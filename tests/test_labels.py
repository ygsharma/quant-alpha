import pandas as pd
import pytest

from quantalpha.features.labels import LabelGenerator


def test_forward_return() -> None:
    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2025-01-02", periods=7),
            "symbol": ["AAPL"] * 7,
            "adj_open": [
                100.0,
                102.0,
                104.0,
                106.0,
                108.0,
                110.0,
                112.0,
            ],
        }
    )

    result = LabelGenerator(horizon=5).generate(df)

    expected = 112.0 / 102.0 - 1.0

    assert result["forward_return_5d"].iloc[0] == (pytest.approx(expected))


def test_missing_future_labels() -> None:
    df = pd.DataFrame(
        {
            "date": pd.bdate_range("2025-01-02", periods=10),
            "symbol": ["AAPL"] * 10,
            "adj_open": [100.0] * 10,
        }
    )

    result = LabelGenerator(horizon=5).generate(df)

    assert result["forward_return_5d"].tail(6).isna().all()
    assert result["forward_return_5d"].count() == 4


def test_invalid_horizon() -> None:
    with pytest.raises(ValueError):
        LabelGenerator(horizon=0)
