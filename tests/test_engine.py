import numpy as np
import pandas as pd
import pytest

from quantalpha.features.engine import FactorEngine
from quantalpha.features.labels import LabelGenerator


def make_market_data(symbol: str) -> pd.DataFrame:
    prices = np.arange(100.0, 180.0)

    return pd.DataFrame(
        {
            "date": pd.bdate_range("2025-01-02", periods=len(prices)),
            "symbol": symbol,
            "open": prices,
            "high": prices + 1.0,
            "low": prices - 1.0,
            "close": prices,
            "adj_close": prices,
            "volume": 1000.0,
        }
    )


def test_no_lookahead_bias() -> None:
    df = make_market_data("AAPL")

    engine = FactorEngine()

    full = engine.compute(df)
    partial = engine.compute(df.iloc[:65])

    pd.testing.assert_frame_equal(
        full.iloc[:65].reset_index(drop=True),
        partial.reset_index(drop=True),
    )


def test_asset_isolation() -> None:
    aapl = make_market_data("AAPL")
    msft = make_market_data("MSFT")

    msft["adj_close"] *= 10.0

    engine = FactorEngine()

    individual = engine.compute(aapl)
    combined = engine.compute(pd.concat([aapl, msft], ignore_index=True))

    result = combined.loc[combined["symbol"] == "AAPL"].reset_index(drop=True)

    pd.testing.assert_frame_equal(individual, result)


def test_missing_session_alignment() -> None:
    aapl = make_market_data("AAPL").drop(index=1)
    msft = make_market_data("MSFT")

    df = pd.concat([aapl, msft], ignore_index=True)

    result = FactorEngine().compute(df)
    result = LabelGenerator(horizon=5).generate(result)

    aapl_result = result.loc[result["symbol"] == "AAPL"]
    msft_result = result.loc[result["symbol"] == "MSFT"]

    # Missing next-day opening price must not be skipped.
    assert pd.isna(aapl_result["forward_return_5d"].iloc[0])

    assert msft_result["forward_return_5d"].iloc[0] == (
        pytest.approx(106.0 / 101.0 - 1.0)
    )
