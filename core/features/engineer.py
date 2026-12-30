import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Text columns with more values than this are names, IDs or free text
MAX_CATEGORIES = 40


class FeatureEngineer:
    """Chooses the columns a model can learn from."""

    def __init__(self):
        self.dropped: dict[str, str] = {}

    def split(self, df: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
        X, y = df.drop(columns=[target]), df[target]
        for column in list(X.columns):
            values = X[column]
            if pd.api.types.is_datetime64_any_dtype(values):
                for part in ("year", "month", "day_of_week"):
                    X[f"{column} ({part})"] = getattr(values.dt, part)
                X = X.drop(columns=column)
            elif reason := self._useless(values):
                self.dropped[column] = reason
                X = X.drop(columns=column)
            elif not pd.api.types.is_numeric_dtype(values):
                X[column] = values.astype(object).where(values.notna(), None)
        if X.empty:
            raise ValueError("No usable columns are left to predict from.")
        return X, y

    @staticmethod
    def _useless(values: pd.Series) -> str | None:
        if values.nunique() < 2:
            return "only one value"
        if pd.api.types.is_numeric_dtype(values):
            steps = values.diff().iloc[1:]
            if len(values) > 20 and (steps == steps.iloc[0]).all():
                return "row number or ID"
        elif values.nunique() > MAX_CATEGORIES:
            return "names, IDs or free text"
        return None

    @staticmethod
    def preprocessor(X: pd.DataFrame) -> ColumnTransformer:
        """Fitted on training rows only, so nothing about the test rows leaks into the model."""
        numbers = X.select_dtypes(include=[np.number, "bool"]).columns
        return ColumnTransformer([
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
            ("cat", make_pipeline(
                SimpleImputer(missing_values=None, strategy="constant", fill_value="(missing)"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), X.columns.drop(numbers)),
        ])
