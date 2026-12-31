import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    median_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from core.features.engineer import FeatureEngineer

SEED = 42
MIN_ROWS = 20
MAX_CLASSES = 20
CV_ROWS = 20_000  # enough to compare models; the winner is trained on every training row
TREE_ROWS = 20_000  # each tree of a forest sees at most this many rows: explaining bigger trees with SHAP takes many minutes

MODELS = {
    "classification": {
        "Logistic regression": lambda: LogisticRegression(max_iter=2000),
        "Random forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=2),
        "Gradient boosting": lambda: HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, random_state=SEED),
    },
    "regression": {
        "Linear regression": lambda: Ridge(),
        "Random forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=SEED, n_jobs=2),
        "Gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, random_state=SEED),
    },
}


def detect_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    return "classification" if y.nunique() <= 10 and (y % 1 == 0).all() else "regression"


def latest_rows(when: pd.Series | None, y: pd.Series, classes: bool) -> pd.Timestamp | None:
    """The date from which on rows are kept for the test: about the latest 20%. None when that is no fair test here."""
    if when is None or when.notna().mean() < 0.95:
        return None
    start = when.dropna().sort_values().iloc[int(0.8 * when.notna().sum())]
    train, test = y[when < start], y[when >= start]  # rows of one moment stay together
    if len(train) < 0.6 * len(y) or len(train) < 0.8 * MIN_ROWS or len(test) < 3:
        return None  # most rows have the same date
    if classes and (test.nunique() < 2 or train.value_counts().reindex(y.unique(), fill_value=0).min() < 4):
        return None  # the test, or the training rows, would miss an answer
    return start


class ModelTrainer:
    """Compares three models with cross-validation on the training rows, then tests the best one on rows it never saw."""

    def train(self, X: pd.DataFrame, y: pd.Series, when: pd.Series | None = None) -> dict:
        """`when`: the date of each row. With it, the models learn from earlier rows and are tested on later ones, as in real use."""
        task = detect_task(y)
        if task == "classification":
            y = y.astype(str)
            if y.nunique() > MAX_CLASSES:
                raise ValueError(f"The target has {y.nunique()} different values. Choose a number, or a column with at most {MAX_CLASSES} categories.")
            y = y[y.map(y.value_counts()) >= 5]  # a class needs a few examples to be learned and tested
            X = X.loc[y.index]
            if y.nunique() < 2:
                raise ValueError("The target needs at least two values with 5 or more rows each.")
        if len(y) < MIN_ROWS:
            raise ValueError(f"At least {MIN_ROWS} rows with a target value are needed.")

        classes = task == "classification"
        when = when.loc[y.index] if when is not None else None
        start = latest_rows(when, y, classes)
        if start is None:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y if classes else None)
        else:  # a row without a date is in neither part: it may be a later one
            X_train, X_test, y_train, y_test = X[when < start], X[when >= start], y[when < start], y[when >= start]
        scoring = "r2" if not classes else "roc_auc" if y.nunique() == 2 else "f1_macro"
        folds = min(5, y_train.value_counts().min()) if classes else 5
        cv = (StratifiedKFold if classes else KFold)(n_splits=folds, shuffle=True, random_state=SEED)
        X_cv = X_train.sample(min(len(X_train), CV_ROWS), random_state=SEED)
        if start is not None:
            X_cv = X_cv.loc[when[X_cv.index].sort_values(kind="stable").index]
            answers = y_train[X_cv.index]
            later = [(a, b) for a, b in TimeSeriesSplit(5).split(X_cv) if not classes or answers.iloc[a].nunique() == y.nunique() == answers.iloc[b].nunique()]
            cv = later or cv

        scores = {}
        for name, make in MODELS[task].items():
            pipeline = Pipeline([("prepare", FeatureEngineer.preprocessor(X)), ("model", make())])
            scores[name] = float(np.mean(cross_val_score(pipeline, X_cv, y_train[X_cv.index], cv=cv, scoring=scoring)))
        best = max(scores, key=scores.get)
        model = Pipeline([("prepare", FeatureEngineer.preprocessor(X)), ("model", MODELS[task][best]())])
        if best == "Random forest" and len(X_train) > TREE_ROWS:
            model.set_params(model__max_samples=TREE_ROWS)
        model.fit(X_train, y_train)
        baseline = (DummyClassifier() if classes else DummyRegressor()).fit(X_train, y_train).predict(X_test)
        predicted = model.predict(X_test)

        if classes:
            metrics = {
                "accuracy": accuracy_score(y_test, predicted),
                "baseline_accuracy": accuracy_score(y_test, baseline),
                "f1_score": f1_score(y_test, predicted, average="weighted"),
            }
            if y.nunique() == 2:
                metrics["roc_auc"] = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
        else:
            metrics = {
                "r2_score": r2_score(y_test, predicted),
                "rmse": root_mean_squared_error(y_test, predicted),
                "median_error": median_absolute_error(y_test, predicted),
                "baseline_rmse": root_mean_squared_error(y_test, baseline),
            }
        metrics = {k: float(v) for k, v in metrics.items()} | {
            "cv_score": scores[best], "cv_measure": scoring, "best_model": best, "models": scores, "test_rows": len(y_test), "task_type": task,
            "tested_on": "random rows" if start is None else f"the latest rows, from {start:%Y-%m-%d} ({when.name})",
        }
        return {"model": model, "metrics": metrics, "task_type": task, "X_test": X_test, "predicted": predicted}
