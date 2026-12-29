import numpy as np
import pandas as pd
import pytest

from quantalpha.features.factors import (
    liquidity,
    ma_deviation,
    momentum,
    reversal,
    volatility,
    volume_ratio,
)


def test_momentum() -> None:
    prices = pd.Series([100.0, 110.0, 120.0])

    result = momentum(prices, 2)

    assert np.isnan(result.iloc[0])
    assert result.iloc[2] == pytest.approx(0.20)


def test_reversal() -> None:
    prices = pd.Series([100.0, 110.0, 120.0])

    result = reversal(prices, 2)

    assert result.iloc[2] == pytest.approx(-0.20)


def test_volatility() -> None:
    prices = pd.Series([100.0, 110.0, 121.0])

    result = volatility(prices, 2)

    assert result.iloc[2] == pytest.approx(0.0)


def test_liquidity() -> None:
    prices = pd.Series([100.0, 200.0])
    volume = pd.Series([1000.0, 2000.0])

    result = liquidity(prices, volume, 2)

    assert result.iloc[1] == pytest.approx(250_000)


def test_volume_ratio() -> None:
    volume = pd.Series([100.0, 200.0, 300.0])

    result = volume_ratio(volume, 3)

    assert result.iloc[2] == pytest.approx(1.5)


def test_ma_deviation() -> None:
    prices = pd.Series([100.0, 110.0, 120.0])

    result = ma_deviation(prices, 3)

    assert result.iloc[2] == pytest.approx(120.0 / 110.0 - 1.0)
