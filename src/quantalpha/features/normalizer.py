import pandas as pd


class FeatureNormalizer:
    def normalize(
        self,
        df: pd.DataFrame,
        features: list[str],
    ) -> pd.DataFrame:
        df = df.copy()

        for feature in features:
            grouped = df.groupby("date")[feature]

            mean = grouped.transform("mean")
            std = grouped.transform("std", ddof=0)

            normalized = (df[feature] - mean) / std.replace(0, float("nan"))

            # Constant features carry no ranking information
            normalized = normalized.mask(
                std.eq(0) & df[feature].notna(),
                0.0,
            )

            df[f"{feature}_z"] = normalized

        return df
