import pandas as pd
import pytest

from quantalpha.features.normalizer import FeatureNormalizer


def test_zscore_normalization() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02"] * 3),
            "symbol": ["AAPL", "MSFT", "NVDA"],
            "momentum": [1.0, 2.0, 3.0],
        }
    )

    result = FeatureNormalizer().normalize(df, ["momentum"])

    values = result["momentum_z"]

    assert values.mean() == pytest.approx(0.0)
    assert values.std(ddof=0) == pytest.approx(1.0)


def test_constant_factor() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02"] * 3),
            "momentum": [2.0, 2.0, 2.0],
        }
    )

    result = FeatureNormalizer().normalize(df, ["momentum"])

    assert (result["momentum_z"] == 0.0).all()


def test_dates_normalized_independently() -> None:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02"] * 2 + ["2025-01-03"] * 2),
            "momentum": [1.0, 3.0, 100.0, 300.0],
        }
    )

    result = FeatureNormalizer().normalize(df, ["momentum"])

    assert result["momentum_z"].tolist() == [-1.0, 1.0, -1.0, 1.0]
