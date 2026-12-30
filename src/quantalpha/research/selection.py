import numpy as np
import pandas as pd

from quantalpha.research.correlation import (
    FactorCorrelationAnalyzer,
)
from quantalpha.research.ic import ICAnalyzer


class FactorSelector:
    def __init__(
        self,
        max_factors: int = 3,
        min_abs_rank_ic: float = 0.01,
        max_correlation: float = 0.80,
    ) -> None:
        if max_factors < 1:
            raise ValueError("max_factors must be positive")

        if not 0 <= min_abs_rank_ic <= 1:
            raise ValueError("Invalid minimum Rank IC")

        if not 0 < max_correlation <= 1:
            raise ValueError("Invalid correlation threshold")

        self.max_factors = max_factors
        self.min_abs_rank_ic = min_abs_rank_ic
        self.max_correlation = max_correlation

    def select(
        self,
        df: pd.DataFrame,
        factors: list[str],
        label: str = "forward_return_5d",
        min_assets: int = 10,
    ) -> dict[str, int]:
        research = df.dropna(subset=[*factors, label])

        ic = ICAnalyzer().compute(
            research,
            factors,
            label=label,
            method="spearman",
            min_assets=min_assets,
        )

        mean_ic = ic.mean().dropna()

        correlation = FactorCorrelationAnalyzer().compute(
            research,
            factors,
            method="spearman",
            min_assets=min_assets,
        )

        return self.select_from_statistics(
            mean_ic,
            correlation,
        )

    def select_from_statistics(
        self,
        mean_ic: pd.Series,
        correlation: pd.DataFrame,
    ) -> dict[str, int]:
        ranked = mean_ic.abs().sort_values(
            ascending=False,
            kind="stable",
        )

        selected: dict[str, int] = {}

        for factor in ranked.index:
            score = float(mean_ic.loc[factor])

            if not np.isfinite(score) or score == 0:
                continue

            if abs(score) < self.min_abs_rank_ic:
                continue

            redundant = False

            for existing in selected:
                corr = float(correlation.loc[factor, existing])

                if not np.isfinite(corr) or abs(corr) >= self.max_correlation:
                    redundant = True
                    break

            if redundant:
                continue

            selected[str(factor)] = 1 if score > 0 else -1

            if len(selected) >= self.max_factors:
                break

        if not selected:
            raise ValueError("No factors satisfy selection criteria")

        return selected
