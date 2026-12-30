import numpy as np
import pandas as pd
import pytest

from quantalpha.portfolio.constructor import LongShortPortfolio


def make_signals() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": [f"STOCK{i}" for i in range(10)],
            "alpha": np.arange(10, dtype=float),
        }
    )


def test_long_short_selection() -> None:
    df = make_signals()

    result = LongShortPortfolio().construct(df)

    longs = result.loc[result["weight"] > 0]
    shorts = result.loc[result["weight"] < 0]

    assert set(longs["symbol"]) == {"STOCK8", "STOCK9"}
    assert set(shorts["symbol"]) == {"STOCK0", "STOCK1"}


def test_portfolio_exposure() -> None:
    result = LongShortPortfolio().construct(make_signals())

    assert result["weight"].sum() == pytest.approx(0.0)

    assert result["weight"].abs().sum() == (pytest.approx(1.0))


def test_equal_weights() -> None:
    result = LongShortPortfolio().construct(make_signals())

    active = result.loc[result["weight"] != 0]

    assert np.allclose(
        active["weight"].abs().to_numpy(),
        0.25,
    )


def test_missing_alpha() -> None:
    df = make_signals()
    df.loc[0, "alpha"] = np.nan

    result = LongShortPortfolio(min_assets=5).construct(df)

    assert result.loc[0, "weight"] == 0.0


def test_insufficient_assets() -> None:
    with pytest.raises(ValueError, match="Insufficient"):
        LongShortPortfolio().construct(make_signals().head(3))


def test_prediction_independent_of_labels() -> None:
    df = make_signals()

    portfolio = LongShortPortfolio()

    original = portfolio.construct(df)

    df["forward_return_5d"] = np.arange(10) * -100

    modified = portfolio.construct(df)

    pd.testing.assert_frame_equal(original, modified)


def test_constant_alpha() -> None:
    df = make_signals()
    df["alpha"] = 1.0

    with pytest.raises(ValueError, match="Constant"):
        LongShortPortfolio().construct(df)
