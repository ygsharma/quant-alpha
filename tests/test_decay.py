import numpy as np
import pandas as pd
import pytest

from quantalpha.research.decay import SignalDecayAnalyzer


def test_signal_decay() -> None:
    values = np.arange(10)

    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "factor": values,
            "forward_return_1d": values,
            "forward_return_5d": -values,
        }
    )

    result = SignalDecayAnalyzer().compute(
        df,
        factors=["factor"],
        horizons=[1, 5],
    )

    assert result.loc["factor", 1] == pytest.approx(1.0)
    assert result.loc["factor", 5] == pytest.approx(-1.0)
