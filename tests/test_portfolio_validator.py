import pandas as pd
import pytest

from quantalpha.portfolio.validator import PortfolioValidator


def make_portfolio() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["AAPL", "MSFT"],
            "signal_date": pd.Timestamp("2025-01-10"),
            "execution_date": pd.Timestamp("2025-01-13"),
            "weight": [0.5, -0.5],
        }
    )


def test_valid_portfolio() -> None:
    PortfolioValidator().validate(make_portfolio())


def test_invalid_net_exposure() -> None:
    df = make_portfolio()
    df["weight"] = [0.6, -0.4]

    with pytest.raises(ValueError, match="dollar neutral"):
        PortfolioValidator().validate(df)


def test_invalid_gross_exposure() -> None:
    df = make_portfolio()
    df["weight"] = [0.8, -0.8]

    with pytest.raises(ValueError, match="gross exposure"):
        PortfolioValidator().validate(df)


def test_invalid_execution_timing() -> None:
    df = make_portfolio()
    df["execution_date"] = df["signal_date"]

    with pytest.raises(ValueError, match="execution timing"):
        PortfolioValidator().validate(df)
