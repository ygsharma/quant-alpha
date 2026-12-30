import numpy as np
import pandas as pd
import pytest

from quantalpha.research.quantiles import QuantileAnalyzer


def test_quantile_returns() -> None:
    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "factor": np.arange(10),
            "label": np.arange(10) / 100,
        }
    )

    analyzer = QuantileAnalyzer()

    result = analyzer.compute(
        df,
        factor="factor",
        label="label",
    )

    assert result.shape == (1, 5)

    assert result.iloc[0, 0] == pytest.approx(0.005)
    assert result.iloc[0, -1] == pytest.approx(0.085)

    spread = analyzer.spread(result)

    assert spread.iloc[0] == pytest.approx(0.08)
