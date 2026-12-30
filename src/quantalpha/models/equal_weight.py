import numpy as np
import pandas as pd

from quantalpha.models.base import BaseAlphaModel


class EqualWeightAlphaModel(BaseAlphaModel):
    def __init__(
        self,
        factor_directions: dict[str, int],
    ) -> None:
        if not factor_directions:
            raise ValueError("At least one factor is required")

        if any(direction not in {-1, 1} for direction in factor_directions.values()):
            raise ValueError("Factor directions must be +1 or -1")

        self.factor_directions = factor_directions.copy()

    def predict(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        columns = [f"{factor}_z" for factor in self.factor_directions]

        missing = set(columns) - set(df.columns)

        if missing:
            raise ValueError(f"Missing normalized factors: {missing}")

        values = df[columns].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        directions = pd.Series(
            {
                f"{factor}_z": direction
                for factor, direction in self.factor_directions.items()
            },
            dtype=float,
        )

        signed_factors = values.mul(
            directions,
            axis="columns",
        )

        alpha = signed_factors.mean(
            axis=1,
            skipna=False,
        )

        return alpha.rename("alpha")
