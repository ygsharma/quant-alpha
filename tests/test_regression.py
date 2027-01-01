import numpy as np
import pandas as pd
import pytest

from quantalpha.models.regression import (
    ModelName,
    RegressionAlphaModel,
)


def make_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)

    x1 = rng.normal(size=500)
    x2 = rng.normal(size=500)

    return pd.DataFrame(
        {
            "factor_a": x1,
            "factor_b": x2,
            "label": 0.02 * x1 - 0.01 * x2,
        }
    )


@pytest.mark.parametrize(
    "model_name",
    ["linear", "ridge", "lightgbm"],
)
def test_model_prediction(model_name: ModelName) -> None:
    df = make_data()

    model = RegressionAlphaModel(
        model_name,
        ["factor_a", "factor_b"],
    )

    model.fit(df, label="label")

    predictions = model.predict(df)

    assert len(predictions) == len(df)
    assert predictions.notna().all()


def test_linear_regression_coefficients() -> None:
    df = make_data()

    model = RegressionAlphaModel(
        "linear",
        ["factor_a", "factor_b"],
    )

    model.fit(df, label="label")

    coefficients = model.feature_importance()

    assert coefficients["factor_a"] == pytest.approx(0.02)
    assert coefficients["factor_b"] == pytest.approx(-0.01)


def test_untrained_model() -> None:
    model = RegressionAlphaModel(
        "linear",
        ["factor_a", "factor_b"],
    )

    with pytest.raises(ValueError, match="fitted"):
        model.predict(make_data())


def test_missing_features() -> None:
    df = make_data()

    model = RegressionAlphaModel(
        "linear",
        ["factor_a", "factor_b"],
    )

    model.fit(df, label="label")

    df.loc[0, "factor_a"] = np.nan

    result = model.predict(df)

    assert pd.isna(result.iloc[0])
    assert result.iloc[1:].notna().all()


def test_prediction_independent_of_labels() -> None:
    df = make_data()

    model = RegressionAlphaModel(
        "ridge",
        ["factor_a", "factor_b"],
    )

    model.fit(df, label="label")

    original = model.predict(df)

    df["label"] *= -100

    modified = model.predict(df)

    pd.testing.assert_series_equal(original, modified)
