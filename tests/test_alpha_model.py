import pandas as pd
import pytest

from quantalpha.models.equal_weight import (
    EqualWeightAlphaModel,
)


def test_equal_weight_alpha() -> None:
    df = pd.DataFrame(
        {
            "momentum_z": [1.2, -1.2],
            "reversal_z": [0.6, -0.6],
            "volatility_z": [-0.9, 0.9],
        }
    )

    model = EqualWeightAlphaModel(
        {
            "momentum": 1,
            "reversal": 1,
            "volatility": -1,
        }
    )

    result = model.predict(df)

    assert result.iloc[0] == pytest.approx(0.9)
    assert result.iloc[1] == pytest.approx(-0.9)


def test_missing_factor_value() -> None:
    df = pd.DataFrame(
        {
            "momentum_z": [1.0],
            "reversal_z": [float("nan")],
        }
    )

    model = EqualWeightAlphaModel({"momentum": 1, "reversal": 1})

    assert model.predict(df).isna().all()


def test_missing_factor_column() -> None:
    df = pd.DataFrame({"momentum_z": [1.0]})

    model = EqualWeightAlphaModel({"momentum": 1, "reversal": 1})

    with pytest.raises(ValueError, match="Missing"):
        model.predict(df)


def test_invalid_direction() -> None:
    with pytest.raises(ValueError):
        EqualWeightAlphaModel({"momentum": 2})


def test_empty_factors() -> None:
    with pytest.raises(ValueError):
        EqualWeightAlphaModel({})


def test_prediction_independent_of_labels() -> None:
    df = pd.DataFrame(
        {
            "momentum_z": [1.0, -1.0],
            "forward_return_5d": [0.1, -0.1],
        }
    )

    model = EqualWeightAlphaModel({"momentum": 1})

    original = model.predict(df)

    df["forward_return_5d"] *= -100

    modified = model.predict(df)

    pd.testing.assert_series_equal(original, modified)
