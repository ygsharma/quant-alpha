import numpy as np
import pandas as pd


class PortfolioValidator:
    def validate(
        self,
        df: pd.DataFrame,
        gross_exposure: float = 1.0,
        tolerance: float = 1e-8,
    ) -> None:
        if df.empty:
            raise ValueError("Empty portfolio")

        if not np.isfinite(df["weight"]).all():
            raise ValueError("Invalid portfolio weights")

        if df.duplicated(subset=["execution_date", "symbol"]).any():
            raise ValueError("Duplicate portfolio positions")

        if df[["signal_date", "execution_date"]].isna().any().any():
            raise ValueError("Missing portfolio dates")

        if (df["execution_date"] <= df["signal_date"]).any():
            raise ValueError("Invalid execution timing")

        grouped = df.groupby("execution_date")["weight"]

        net = grouped.sum()

        gross = df["weight"].abs().groupby(df["execution_date"]).sum()

        if not np.allclose(
            net.to_numpy(),
            0.0,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ValueError("Portfolio is not dollar neutral")

        if not np.allclose(
            gross.to_numpy(),
            gross_exposure,
            atol=tolerance,
            rtol=0.0,
        ):
            raise ValueError("Invalid gross exposure")
