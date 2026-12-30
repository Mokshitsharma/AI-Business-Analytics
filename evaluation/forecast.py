"""
One-week-ahead sales forecasts, tested by rolling forward in time.

Every method is a function of (history, week): it gets only the weeks before the one it forecasts, so it cannot
read the future. The app has no forecaster of its own; its three regression models (core/models/trainer.py) are
candidates here, next to simple time-series rules.
"""

import warnings
from collections.abc import Callable
from functools import partial

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.pipeline import Pipeline

from core.features.engineer import FeatureEngineer
from core.models.trainer import MODELS

YEAR = 52
HOLDOUT = 12
WARM_UP = YEAR  # the first scored week has a year of history
Method = Callable[[pd.Series, pd.Timestamp], float]


def same_as_last_week(history: pd.Series, week: pd.Timestamp) -> float:
    return float(history.iloc[-1])


def average(history: pd.Series, week: pd.Timestamp, weeks: int = 4) -> float:
    return float(history.iloc[-weeks:].mean())


def smoothing(history: pd.Series, week: pd.Timestamp, alpha: float) -> float:
    return float(history.ewm(alpha=alpha, adjust=False).mean().iloc[-1])


def year_ago_change(history: pd.Series, weeks: int, smooth: int = 1) -> float:
    """Last year: the week to forecast, relative to the `weeks` weeks before it. 1 when that is not known."""
    y, t = history.to_numpy(), len(history)
    at = t - YEAR
    if at < 1:
        return 1.0
    side = smooth // 2
    before = y[max(0, at - weeks):at].mean()
    now = y[max(0, at - side):at + side + 1].mean()  # at + side is still about 51 weeks ago
    return float(np.clip(now / before, 0, 3)) if before > 0 else 1.0


def seasonal(history: pd.Series, week: pd.Timestamp, weeks: int, strength: float, smooth: int) -> float:
    """Recent level, moved the way last year moved. `strength` 0 ignores last year, 1 follows it fully."""
    return average(history, week, weeks) * year_ago_change(history, weeks, smooth) ** strength


def features(history: pd.Series, week: pd.Timestamp) -> dict[str, float]:
    """What is known before `week` starts. Sales are relative to the last 4 weeks, so growth does not matter."""
    y = history.to_numpy()
    level = y[-4:].mean() or 1.0
    angle = 2 * np.pi * week.dayofyear / 365.25
    return {
        "lag_1": y[-1] / level, "lag_2": y[-2] / level, "lag_3": y[-3] / level, "average_8": y[-8:].mean() / level,
        "year_ago_change": year_ago_change(history, 4), "year_sin": np.sin(angle), "year_cos": np.cos(angle),
    }


def app_model(history: pd.Series, week: pd.Timestamp, name: str) -> float:
    """One of the app's regression models, trained again each week on the weeks already finished."""
    rows, answers = [], []
    for t in range(8, len(history)):
        past = history.iloc[:t]
        rows.append(features(past, history.index[t]))
        answers.append(history.iloc[t] / (past.iloc[-4:].mean() or 1.0))
    X = pd.DataFrame(rows)
    model = Pipeline([("prepare", FeatureEngineer.preprocessor(X)), ("model", MODELS["regression"][name]())]).fit(X, np.array(answers))
    ratio = float(model.predict(pd.DataFrame([features(history, week)]))[0])
    return max(ratio, 0.0) * float(history.iloc[-4:].mean())


BASELINES: dict[str, Method] = {"same as last week": same_as_last_week, "4-week average": average}


def candidates() -> dict[str, Method]:
    found: dict[str, Method] = {}
    for k in (2, 3, 6, 8):
        found[f"{k}-week average"] = partial(average, weeks=k)
    for alpha in (0.2, 0.35, 0.5, 0.65, 0.8):
        found[f"smoothing alpha={alpha}"] = partial(smoothing, alpha=alpha)
    for k in (1, 2, 4, 8):
        for strength in (0.25, 0.5, 0.75, 1.0):
            for smooth in (1, 3):
                found[f"seasonal weeks={k} strength={strength} smooth={smooth}"] = partial(seasonal, weeks=k, strength=strength, smooth=smooth)
    for name in MODELS["regression"]:
        found[f"app model: {name}"] = partial(app_model, name=name)
    return found


def _one(method: Method, history: pd.Series, week: pd.Timestamp) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return method(history, week)


def rolling(methods: dict[str, Method], sales: pd.Series, start: int, jobs: int = 1) -> pd.DataFrame:
    """Forecasts of every week from position `start`, each made with the weeks before it only."""
    work = [(name, t) for name in methods for t in range(start, len(sales))]
    values = Parallel(n_jobs=jobs)(delayed(_one)(methods[name], sales.iloc[:t].copy(), sales.index[t]) for name, t in work)
    table = pd.DataFrame(index=sales.index[start:], columns=list(methods), dtype=float)
    for (name, t), value in zip(work, values, strict=True):
        table.loc[sales.index[t], name] = value
    return table


def mae(actual: pd.Series, forecast: pd.Series) -> float:
    return float((actual - forecast).abs().mean())


def interval_width(errors: pd.Series, level: float = 0.95) -> float:
    """Half width of the forecast interval: the conformal quantile of earlier absolute errors."""
    ordered = np.sort(errors.abs().to_numpy())
    return float(ordered[min(int(np.ceil((len(ordered) + 1) * level)), len(ordered)) - 1])


def bootstrap(errors: pd.DataFrame, model: str, base: str, block: int = 3, draws: int = 10_000, seed: int = 42) -> dict[str, list[float]]:
    """95% intervals from resampled runs of `block` neighbouring weeks, the same weeks for both methods."""
    a, b = errors[model].abs().to_numpy(), errors[base].abs().to_numpy()
    n, rng = len(a), np.random.default_rng(seed)
    starts = rng.integers(0, n, (draws, int(np.ceil(n / block))))
    rows = ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
    ours, theirs = a[rows].mean(axis=1), b[rows].mean(axis=1)

    def ci(values: np.ndarray) -> list[float]:
        return [float(v) for v in np.quantile(values, [0.025, 0.975])]
    return {"mae": ci(ours), "baseline_mae": ci(theirs), "improvement": ci(1 - ours / theirs)}
