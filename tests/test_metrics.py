import math

import pandas as pd
import pytest

from quantalpha.analytics.metrics import (
    annualized_return,
    annualized_volatility,
    calmar_ratio,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
    total_return,
    win_rate,
)


def test_total_return() -> None:
    returns = pd.Series([0.10, -0.10])

    assert total_return(returns) == pytest.approx(-0.01)


def test_annualized_return() -> None:
    returns = pd.Series([0.001] * 252)

    expected = 1.001**252 - 1

    assert annualized_return(returns) == (pytest.approx(expected))


def test_volatility_and_sharpe() -> None:
    returns = pd.Series([0.01, 0.02, 0.03])

    assert annualized_volatility(returns) == (pytest.approx(0.01 * math.sqrt(252)))

    assert sharpe_ratio(returns) == (pytest.approx(2.0 * math.sqrt(252)))


def test_sortino_ratio() -> None:
    returns = pd.Series([0.02, -0.01, 0.02])

    downside = math.sqrt(0.01**2 / 3)

    expected = 0.01 / downside * math.sqrt(252)

    assert sortino_ratio(returns) == (pytest.approx(expected))


def test_maximum_drawdown() -> None:
    nav = pd.Series([100.0, 120.0, 108.0, 130.0])

    assert maximum_drawdown(nav, 100.0) == (pytest.approx(-0.10))


def test_initial_capital_drawdown() -> None:
    nav = pd.Series([95.0, 98.0, 100.0])

    assert maximum_drawdown(nav, 100.0) == (pytest.approx(-0.05))


def test_calmar_ratio() -> None:
    assert calmar_ratio(0.15, -0.10) == (pytest.approx(1.5))


def test_win_rate() -> None:
    returns = pd.Series([0.01, -0.02, 0.03, 0.0])

    assert win_rate(returns) == pytest.approx(0.5)


def test_zero_volatility() -> None:
    returns = pd.Series([0.0] * 10)

    assert math.isnan(sharpe_ratio(returns))
