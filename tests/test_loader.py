from pathlib import Path

import pandas as pd
import pytest

from quantalpha.data.loader import DataLoader


def test_save_and_load(
    tmp_path: Path,
    sample_data: pd.DataFrame,
) -> None:
    loader = DataLoader(tmp_path / "test.parquet")

    loader.save(sample_data)
    loaded_data = loader.load()

    pd.testing.assert_frame_equal(
        sample_data,
        loaded_data,
    )


def test_missing_file(tmp_path: Path) -> None:
    loader = DataLoader(tmp_path / "missing.parquet")

    with pytest.raises(FileNotFoundError):
        loader.load()
