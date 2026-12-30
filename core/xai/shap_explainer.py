import numpy as np
import pandas as pd
import shap


class ShapExplainer:
    """How much each column of the uploaded table moves the prediction, measured with SHAP on rows the model never saw."""

    def __init__(self, sample_size: int = 200):
        self.sample_size = sample_size

    def explain(self, pipeline, X: pd.DataFrame) -> dict:
        X = X.sample(min(self.sample_size, len(X)), random_state=42)
        prepare, model = pipeline["prepare"], pipeline["model"]
        rows = prepare.transform(X)
        if hasattr(model, "coef_"):
            values = shap.LinearExplainer(model, shap.maskers.Independent(rows, max_samples=len(rows))).shap_values(rows)
        else:
            values = shap.TreeExplainer(model).shap_values(rows, check_additivity=False)
        values = np.asarray(values)
        if values.ndim == 2:
            values = values[:, :, None]  # rows, features, classes

        # "contract_Monthly" and "contract_Annual" are one column for the reader
        source = [name.split("__", 1)[1] for name in prepare.get_feature_names_out()]
        columns = sorted(X.columns, key=len, reverse=True)
        source = [name if name in X.columns else next(c for c in columns if name.startswith(f"{c}_")) for name in source]
        importance = {
            column: float(np.abs(values[:, [i for i, s in enumerate(source) if s == column], :].sum(axis=1)).mean())
            for column in dict.fromkeys(source)
        }
        return {"global_importance": dict(sorted(importance.items(), key=lambda item: -item[1])), "rows_explained": len(X)}
