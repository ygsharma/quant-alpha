import pandas as pd
import pytest

from quantalpha.research.selection import FactorSelector


def test_factor_selection() -> None:
    mean_ic = pd.Series(
        {
            "momentum": 0.05,
            "reversal": 0.03,
            "volatility": -0.04,
            "volume": 0.001,
        }
    )

    factors = mean_ic.index

    correlation = pd.DataFrame(
        0.0,
        index=factors,
        columns=factors,
    )

    result = FactorSelector().select_from_statistics(
        mean_ic,
        correlation,
    )

    assert result == {
        "momentum": 1,
        "volatility": -1,
        "reversal": 1,
    }


def test_redundant_factors() -> None:
    factors = ["momentum_20d", "momentum_60d", "reversal"]

    mean_ic = pd.Series(
        [0.05, 0.04, 0.03],
        index=factors,
    )

    correlation = pd.DataFrame(
        [
            [1.0, 0.95, 0.1],
            [0.95, 1.0, 0.2],
            [0.1, 0.2, 1.0],
        ],
        index=factors,
        columns=factors,
    )

    result = FactorSelector().select_from_statistics(
        mean_ic,
        correlation,
    )

    assert result == {
        "momentum_20d": 1,
        "reversal": 1,
    }


def test_max_factors() -> None:
    factors = ["a", "b", "c"]

    mean_ic = pd.Series(
        [0.05, 0.04, 0.03],
        index=factors,
    )

    correlation = pd.DataFrame(
        0.0,
        index=factors,
        columns=factors,
    )

    result = FactorSelector(max_factors=2).select_from_statistics(
        mean_ic,
        correlation,
    )

    assert len(result) == 2


def test_no_eligible_factors() -> None:
    mean_ic = pd.Series({"factor": 0.001})

    correlation = pd.DataFrame(
        [[1.0]],
        index=["factor"],
        columns=["factor"],
    )

    with pytest.raises(ValueError, match="No factors"):
        FactorSelector().select_from_statistics(
            mean_ic,
            correlation,
        )
