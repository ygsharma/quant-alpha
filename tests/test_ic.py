import numpy as np
import pandas as pd
import pytest

from quantalpha.research.ic import ICAnalyzer


@pytest.mark.parametrize(
    "direction",
    [1.0, -1.0],
)
def test_perfect_rank_ic(direction: float) -> None:
    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "factor": np.arange(10),
            "label": direction * np.arange(10),
        }
    )

    result = ICAnalyzer().compute(
        df,
        ["factor"],
        label="label",
    )

    assert result["factor"].iloc[0] == pytest.approx(direction)


def test_constant_factor() -> None:
    df = pd.DataFrame(
        {
            "date": pd.Timestamp("2025-01-02"),
            "factor": [1.0] * 10,
            "label": np.arange(10),
        }
    )

    result = ICAnalyzer().compute(
        df,
        ["factor"],
        label="label",
    )

    assert result["factor"].isna().all()


def test_ic_summary() -> None:
    ic = pd.DataFrame({"factor": [0.1, 0.2, 0.3]})

    result = ICAnalyzer().summarize(ic)

    assert result.loc["factor", "mean_ic"] == (pytest.approx(0.2))

    assert result.loc["factor", "icir"] == (pytest.approx(2.0))
