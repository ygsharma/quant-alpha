from abc import ABC, abstractmethod

import pandas as pd


class BaseAlphaModel(ABC):
    @abstractmethod
    def predict(
        self,
        df: pd.DataFrame,
    ) -> pd.Series:
        """Generate an alpha score for each observation."""
        raise NotImplementedError
