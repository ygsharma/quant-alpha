from pathlib import Path

import pandas as pd


class DataLoader:
    def __init__(
        self,
        path: str | Path = "data/raw/market_data.parquet",
    ) -> None:
        self.path = Path(path)

    def save(self, df: pd.DataFrame) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        df.to_parquet(self.path, index=False)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            raise FileNotFoundError(f"Market data not found: {self.path}")

        df = pd.read_parquet(self.path)

        df["date"] = pd.to_datetime(df["date"])

        return df.sort_values(["date", "symbol"]).reset_index(drop=True)
