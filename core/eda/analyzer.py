from typing import Any

import numpy as np
import pandas as pd


class EDAAnalyzer:
    """Performs exploratory data analysis and returns structured insights."""

    def analyze(self, df: pd.DataFrame) -> dict[str, Any]:
        return {
            "summary_stats": self._summary_statistics(df),
            "correlations": self._correlation_analysis(df),
            "distributions": self._distribution_analysis(df),
        }

    def _summary_statistics(self, df: pd.DataFrame) -> dict[str, Any]:
        return df.describe(include="all").to_dict()

    def _correlation_analysis(self, df: pd.DataFrame) -> dict[str, Any]:
        numeric_df = df.select_dtypes(include=np.number)

        if numeric_df.empty:
            return {}

        corr_matrix = numeric_df.corr()

        return {
            "correlation_matrix": corr_matrix.to_dict(),
            "high_correlations": self._get_high_correlations(corr_matrix),
        }

    def _get_high_correlations(
        self, corr_matrix: pd.DataFrame, threshold: float = 0.7
    ) -> dict[str, float]:

        high_corr = {}

        for i in range(len(corr_matrix.columns)):
            for j in range(i):
                val = corr_matrix.iloc[i, j]
                if abs(val) > threshold:
                    col1 = corr_matrix.columns[i]
                    col2 = corr_matrix.columns[j]
                    high_corr[f"{col1}__{col2}"] = float(val)

        return high_corr

    def _distribution_analysis(self, df: pd.DataFrame) -> dict[str, Any]:
        distributions = {}

        numeric_cols = df.select_dtypes(include=np.number).columns

        for col in numeric_cols:
            distributions[col] = {
                "mean": float(df[col].mean()),
                "median": float(df[col].median()),
                "std": float(df[col].std()),
                "skew": float(df[col].skew()),
                "kurtosis": float(df[col].kurtosis()),
            }

        return distributions
