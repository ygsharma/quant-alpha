from typing import Literal

import pandas as pd

from quantalpha.research.ic import ICAnalyzer


class SignalDecayAnalyzer:
    def compute(
        self,
        df: pd.DataFrame,
        factors: list[str],
        horizons: list[int],
        method: Literal["pearson", "spearman"] = "spearman",
        min_assets: int = 10,
    ) -> pd.DataFrame:
        analyzer = ICAnalyzer()

        labels = [f"forward_return_{h}d" for h in horizons]

        # Compare horizons using the same observations.
        common = df.dropna(subset=labels)

        results = {}

        for horizon in horizons:
            ic = analyzer.compute(
                df=common,
                factors=factors,
                label=f"forward_return_{horizon}d",
                method=method,
                min_assets=min_assets,
            )

            results[horizon] = ic.mean()

        return pd.DataFrame(results).rename_axis("horizon", axis=1).sort_index(axis=1)
