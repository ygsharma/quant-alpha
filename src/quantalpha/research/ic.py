from typing import Literal

import numpy as np
import pandas as pd


class ICAnalyzer:
    def compute(
        self,
        df: pd.DataFrame,
        factors: list[str],
        label: str = "forward_return_5d",
        method: Literal["pearson", "spearman"] = "spearman",
        min_assets: int = 10,
    ) -> pd.DataFrame:
        if method not in {"pearson", "spearman"}:
            raise ValueError("Unsupported correlation method")

        records = []

        for date, group in df.groupby("date"):
            record = {"date": date}

            for factor in factors:
                valid = group[[factor, label]].dropna()

                if (
                    len(valid) < min_assets
                    or valid[factor].nunique() < 2
                    or valid[label].nunique() < 2
                ):
                    record[factor] = np.nan
                    continue

                record[factor] = valid[factor].corr(
                    valid[label],
                    method=method,
                )

            records.append(record)

        return (
            pd.DataFrame(
                records,
                columns=["date", *factors],
            )
            .set_index("date")
            .sort_index()
        )

    def summarize(self, ic: pd.DataFrame) -> pd.DataFrame:
        mean = ic.mean()
        std = ic.std()

        return pd.DataFrame(
            {
                "mean_ic": mean,
                "std_ic": std,
                "icir": mean / std.replace(0, np.nan),
                "positive_ic_ratio": (
                    ic.gt(0).sum() / ic.count().astype(float).replace(0.0, np.nan)
                ),
                "observations": ic.count(),
            }
        ).sort_values("mean_ic", ascending=False)
