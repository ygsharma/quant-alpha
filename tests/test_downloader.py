import pandas as pd
import pytest

from quantalpha.data.downloader import DataDownloader


def test_download_symbol(
    monkeypatch: pytest.MonkeyPatch,
    sample_data: pd.DataFrame,
) -> None:
    mock_data = sample_data.drop(columns=["symbol"]).set_index("date")

    mock_data.index.name = "Date"

    mock_data.columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Adj Close",
        "Volume",
    ]

    monkeypatch.setattr(
        "quantalpha.data.downloader.yf.download",
        lambda **kwargs: mock_data,
    )

    downloader = DataDownloader(
        "2025-01-01",
        "2026-01-01",
    )

    result = downloader.download_symbol("AAPL")

    pd.testing.assert_frame_equal(result, sample_data)
