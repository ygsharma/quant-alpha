from typing import Literal

import pandas as pd


class FactorCorrelationAnalyzer:
    def compute(
        self,
        df: pd.DataFrame,
        factors: list[str],
        method: Literal["pearson", "spearman"] = "spearman",
        min_assets: int = 10,
    ) -> pd.DataFrame:
        matrices: list[pd.DataFrame] = []

        for _, group in df.groupby("date"):
            values = group[factors]

            if len(values) < min_assets:
                continue

            matrices.append(
                values.corr(
                    method=method,
                    min_periods=min_assets,
                )
            )

        if not matrices:
            return pd.DataFrame(
                index=factors,
                columns=factors,
                dtype=float,
            )

        return (
            pd.concat(matrices)
            .groupby(level=0)
            .mean()
            .reindex(index=factors, columns=factors)
        )
