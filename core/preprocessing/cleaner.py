import pandas as pd


class DataCleaner:
    """Removes repeated rows and useless columns, and finds the dates. Gaps are filled later, inside the model pipeline."""

    def clean(self, df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, dict]:
        """Returns the clean table, and a report on the data as it was uploaded."""
        if target not in df.columns:
            raise ValueError(f"Target column '{target}' not found in dataset")
        quality = {
            "num_rows": len(df),
            "num_columns": len(df.columns),
            "duplicate_rows": int(df.duplicated().sum()),
            "missing_values": {c: int(n) for c, n in df.isna().sum().items()},
            "rows_without_target": int(df[target].isna().sum()),
        }
        # A row without an answer cannot teach or test the model, so it is left out and never guessed
        df = df.drop_duplicates().dropna(subset=[target]).dropna(axis=1, how="all").reset_index(drop=True)
        for column in df.columns.drop(target):
            df[column] = self._as_dates(df[column])
        return df, quality

    @staticmethod
    def _as_dates(column: pd.Series) -> pd.Series:
        if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_datetime64_any_dtype(column):
            return column
        text = column.dropna().astype(str)
        if text.empty or not text.str.contains(r"\d{1,4}[-/. ]\w+[-/. ]\d{1,4}", regex=True).mean() > 0.8:
            return column
        dates = pd.to_datetime(column.astype("string"), errors="coerce", format="mixed", dayfirst=not text.str.match(r"\d{4}").all())
        return dates if dates.notna().sum() >= 0.8 * len(text) else column
