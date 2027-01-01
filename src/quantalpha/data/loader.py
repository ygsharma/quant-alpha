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
            raise FileNotFoundError(f"Data not found: {self.path}")

        df = pd.read_parquet(self.path)

        date_columns = [
            "date",
            "signal_date",
            "execution_date",
        ]

        for column in date_columns:
            if column in df.columns:
                df[column] = pd.to_datetime(df[column])

        if "execution_date" in df.columns:
            sort_columns = ["execution_date"]
        elif "date" in df.columns:
            sort_columns = ["date"]
        else:
            sort_columns = []

        if "symbol" in df.columns:
            sort_columns.append("symbol")

        if sort_columns:
            df = df.sort_values(sort_columns)

        return df.reset_index(drop=True)
