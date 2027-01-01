import pandas as pd
import pytest

from quantalpha.analytics.performance import PerformanceAnalyzer


def make_results() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nav": [1000.0, 1100.0, 990.0],
            "net_return": [0.0, 0.10, -0.10],
            "gross_pnl": [0.0, 100.0, -110.0],
            "net_pnl": [0.0, 100.0, -110.0],
            "transaction_cost": [0.0, 0.0, 0.0],
            "turnover": [1.0, 0.0, 0.0],
            "is_rebalance": [True, False, False],
            "is_liquidation": [False, False, False],
        }
    )


def test_performance_summary() -> None:
    analyzer = PerformanceAnalyzer(initial_capital=1000.0)

    report = analyzer.summarize(make_results())

    assert report["final_nav"] == pytest.approx(990.0)
    assert report["total_return"] == pytest.approx(-0.01)
    assert report["maximum_drawdown"] == pytest.approx(-0.10)
    assert report["net_pnl"] == pytest.approx(-10.0)


def test_monthly_returns() -> None:
    returns = pd.Series(
        [0.10, -0.10, 0.05],
        index=pd.to_datetime(
            [
                "2025-01-02",
                "2025-01-03",
                "2025-02-03",
            ]
        ),
    )

    result = PerformanceAnalyzer().monthly_returns(returns)

    assert result.iloc[0] == pytest.approx(-0.01)
    assert result.iloc[1] == pytest.approx(0.05)


def test_rolling_sharpe() -> None:
    returns = pd.Series([0.01, -0.01, 0.02])

    result = PerformanceAnalyzer().rolling_sharpe(
        returns,
        window=2,
    )

    assert pd.isna(result.iloc[0])
    assert result.iloc[1] == pytest.approx(0.0)


def test_empty_results() -> None:
    with pytest.raises(ValueError, match="Empty"):
        PerformanceAnalyzer().summarize(pd.DataFrame())
