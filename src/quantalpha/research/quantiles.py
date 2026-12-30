import pandas as pd


class QuantileAnalyzer:
    def compute(
        self,
        df: pd.DataFrame,
        factor: str,
        label: str = "forward_return_5d",
        n_quantiles: int = 5,
    ) -> pd.DataFrame:
        if n_quantiles < 2:
            raise ValueError("At least two quantiles required")

        records: list[dict] = []

        for date, group in df.groupby("date"):
            valid = group[[factor, label]].dropna().copy()

            if len(valid) < 2 * n_quantiles or valid[factor].nunique() < n_quantiles:
                continue

            try:
                valid["quantile"] = (
                    pd.qcut(
                        valid[factor],
                        q=n_quantiles,
                        labels=False,
                    )
                    + 1
                )
            except ValueError:
                # Skip dates with non-unique quantile boundaries.
                continue

            returns = valid.groupby("quantile")[label].mean()

            for quantile, value in returns.items():
                records.append(
                    {
                        "date": date,
                        "quantile": quantile,
                        "return": value,
                    }
                )

        if not records:
            return pd.DataFrame(columns=list(range(1, n_quantiles + 1)))

        return (
            pd.DataFrame(records)
            .pivot(
                index="date",
                columns="quantile",
                values="return",
            )
            .reindex(columns=range(1, n_quantiles + 1))
            .sort_index()
        )

    def summarize(
        self,
        quantile_returns: pd.DataFrame,
    ) -> pd.Series:
        return quantile_returns.mean()

    def spread(
        self,
        quantile_returns: pd.DataFrame,
    ) -> pd.Series:
        return quantile_returns.iloc[:, -1] - quantile_returns.iloc[:, 0]
