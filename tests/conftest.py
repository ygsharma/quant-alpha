import pandas as pd
import pytest


@pytest.fixture
def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-01-02", "2025-01-03"]),
            "symbol": ["AAPL", "AAPL"],
            "open": [100.0, 102.0],
            "high": [105.0, 107.0],
            "low": [98.0, 101.0],
            "close": [102.0, 105.0],
            "adj_close": [101.0, 104.0],
            "volume": [1000000, 1200000],
        }
    )
