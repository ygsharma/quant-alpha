from typing import Any, Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import LinearRegression, Ridge

from quantalpha.models.base import BaseAlphaModel

ModelName = Literal["linear", "ridge", "lightgbm"]


class RegressionAlphaModel(BaseAlphaModel):
    def __init__(
        self,
        model_name: ModelName,
        features: list[str],
        params: dict[str, Any] | None = None,
    ) -> None:
        if not features:
            raise ValueError("Features cannot be empty")

        if len(set(features)) != len(features):
            raise ValueError("Duplicate features")

        self.model_name = model_name
        self.features = features.copy()
        self.params = params or {}
        self.is_fitted = False

        if model_name == "linear":
            self.model = LinearRegression(**self.params)

        elif model_name == "ridge":
            self.model = Ridge(**self.params)

        elif model_name == "lightgbm":
            self.model = LGBMRegressor(**self.params)

        else:
            raise ValueError("Unsupported model")

    def fit(
        self,
        df: pd.DataFrame,
        label: str = "forward_return_5d",
    ) -> None:
        if label in self.features:
            raise ValueError("Label cannot be a feature")

        train = (
            df[[*self.features, label]]
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .dropna()
        )

        if train.empty:
            raise ValueError("Empty training dataset")

        X = train[self.features]
        y = train[label].to_numpy(dtype=float)

        self.model.fit(X, y)

        self.is_fitted = True

    def predict(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        if not self.is_fitted:
            raise ValueError("Model has not been fitted")

        X = df[self.features].replace(
            [np.inf, -np.inf],
            np.nan,
        )

        valid = X.notna().all(axis=1)

        predictions = pd.Series(
            np.nan,
            index=df.index,
            dtype=float,
            name="alpha",
        )

        if valid.any():
            predictions.loc[valid] = np.asarray(
                self.model.predict(X.loc[valid]),
                dtype=float,
            )

        return predictions

    def feature_importance(self) -> pd.Series:
        if not self.is_fitted:
            raise ValueError("Model has not been fitted")

        if isinstance(self.model, LGBMRegressor):
            values = np.asarray(
                self.model.feature_importances_,
                dtype=float,
            )
        else:
            values = np.asarray(
                self.model.coef_,
                dtype=float,
            )

        return pd.Series(
            values,
            index=self.features,
            name=self.model_name,
            dtype=float,
        )
