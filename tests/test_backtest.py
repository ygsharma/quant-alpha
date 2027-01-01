import numpy as np
import pandas as pd
import pytest

from quantalpha.backtesting.engine import BacktestEngine


def make_market_data() -> pd.DataFrame:
    dates = pd.to_datetime(
        [
            "2025-01-06",
            "2025-01-07",
            "2025-01-08",
        ]
    )

    prices = [100.0, 100.0, 110.0, 90.0, 110.0, 90.0]

    return pd.DataFrame(
        {
            "date": dates.repeat(2),
            "symbol": ["AAPL", "MSFT"] * 3,
            "open": prices,
            "close": prices,
            "adj_close": prices,
        }
    )


def make_weights() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal_date": pd.Timestamp("2025-01-03"),
            "execution_date": pd.Timestamp("2025-01-06"),
            "symbol": ["AAPL", "MSFT"],
            "weight": [0.5, -0.5],
        }
    )


def test_portfolio_pnl() -> None:
    engine = BacktestEngine(
        initial_capital=1000,
        transaction_cost_bps=0,
        liquidate_at_end=False,
    )

    result = engine.run(
        make_market_data(),
        make_weights(),
    )

    assert result["nav"].iloc[0] == pytest.approx(1000)
    assert result["nav"].iloc[1] == pytest.approx(1100)
    assert result["gross_pnl"].iloc[1] == pytest.approx(100)


def test_transaction_costs() -> None:
    engine = BacktestEngine(
        initial_capital=1000,
        transaction_cost_bps=10,
        liquidate_at_end=True,
    )

    result = engine.run(
        make_market_data(),
        make_weights(),
    )

    assert result["transaction_cost"].iloc[0] == (pytest.approx(1.0))

    assert result["transaction_cost"].iloc[-1] == (pytest.approx(1.0))

    assert result["nav"].iloc[-1] == (pytest.approx(1098.0))


def test_weight_drift() -> None:
    engine = BacktestEngine(
        initial_capital=1000,
        transaction_cost_bps=0,
        liquidate_at_end=False,
    )

    result = engine.run(
        make_market_data(),
        make_weights(),
    )

    assert result["net_exposure"].iloc[0] == (pytest.approx(0.0))

    assert result["net_exposure"].iloc[1] == (pytest.approx(100 / 1100))


def test_terminal_liquidation() -> None:
    engine = BacktestEngine(
        transaction_cost_bps=0,
        liquidate_at_end=True,
    )

    result = engine.run(
        make_market_data(),
        make_weights(),
    )

    assert result["gross_exposure"].iloc[-1] == 0.0

    assert result["cash"].iloc[-1] == (pytest.approx(result["nav"].iloc[-1]))


def test_accounting_identity() -> None:
    engine = BacktestEngine(
        initial_capital=1000,
        transaction_cost_bps=10,
    )

    result = engine.run(
        make_market_data(),
        make_weights(),
    )

    expected_nav = 1000 + result["net_pnl"].cumsum()

    assert np.allclose(
        result["nav"],
        expected_nav,
    )


def test_actual_rebalance_turnover() -> None:
    weights = make_weights()

    next_weights = weights.copy()
    next_weights["signal_date"] = pd.Timestamp("2025-01-06")
    next_weights["execution_date"] = pd.Timestamp("2025-01-07")

    weights = pd.concat(
        [weights, next_weights],
        ignore_index=True,
    )

    engine = BacktestEngine(
        initial_capital=1000,
        transaction_cost_bps=0,
        liquidate_at_end=False,
    )

    result = engine.run(
        make_market_data(),
        weights,
    )

    assert result["traded_notional"].iloc[1] == (pytest.approx(100.0))

    assert result["turnover"].iloc[1] == (pytest.approx(100 / 1100))


def test_missing_active_price() -> None:
    market_data = make_market_data()

    market_data.loc[2, "open"] = np.nan

    engine = BacktestEngine()

    with pytest.raises(ValueError, match="Invalid price"):
        engine.run(
            market_data,
            make_weights(),
        )
