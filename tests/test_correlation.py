import numpy as np
import pandas as pd
import pytest

from quantalpha.research.correlation import (
    FactorCorrelationAnalyzer,
)


def test_factor_correlation() -> None:
    values = np.arange(10)

    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "factor_a": values,
            "factor_b": values * 2,
            "factor_c": -values,
        }
    )

    result = FactorCorrelationAnalyzer().compute(
        df,
        factors=["factor_a", "factor_b", "factor_c"],
    )

    assert result.loc["factor_a", "factor_b"] == (pytest.approx(1.0))

    assert result.loc["factor_a", "factor_c"] == (pytest.approx(-1.0))
