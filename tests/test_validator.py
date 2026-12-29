import pandas as pd
import pytest

from quantalpha.data.validator import DataValidator


def test_valid_data(sample_data: pd.DataFrame) -> None:
    DataValidator().validate(sample_data)


def test_duplicate_records(
    sample_data: pd.DataFrame,
) -> None:
    df = pd.concat([sample_data, sample_data])

    with pytest.raises(ValueError, match="Duplicate"):
        DataValidator().validate(df)


def test_negative_price(
    sample_data: pd.DataFrame,
) -> None:
    sample_data.loc[0, "close"] = -10.0

    with pytest.raises(ValueError, match="Non-positive"):
        DataValidator().validate(sample_data)


def test_missing_column(
    sample_data: pd.DataFrame,
) -> None:
    df = sample_data.drop(columns=["volume"])

    with pytest.raises(ValueError, match="Missing columns"):
        DataValidator().validate(df)


def test_invalid_high(
    sample_data: pd.DataFrame,
) -> None:
    sample_data.loc[0, "high"] = 90.0

    with pytest.raises(ValueError, match="Invalid high"):
        DataValidator().validate(sample_data)


def test_negative_volume(
    sample_data: pd.DataFrame,
) -> None:
    sample_data.loc[0, "volume"] = -100

    with pytest.raises(ValueError, match="Negative"):
        DataValidator().validate(sample_data)
