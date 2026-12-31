"""
Compares every figure in the saved app reports (scripts/audit_app_report.py) with separate calculations.

  python scripts/check_app_report.py 1 Quantity

Nothing from core/ or reporting/ is imported: counts and averages are recomputed with pandas from the raw rows, and the
model scores by training again with scikit-learn. A trend is recomputed as it is worded ("average in the first 3 months").
"""

import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pypdf import PdfReader
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.online_retail import load_raw
from scripts.audit_app_report import FOLDER, part

ROWS: list[dict] = []


def shown_number(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}".rstrip("0").rstrip(".")


def compare(figure: str, shown, expected) -> None:
    ROWS.append({"figure": figure, "report": str(shown), "recomputed": str(expected), "verdict": "ok" if str(shown) == str(expected) else "WRONG"})


def read_html(path: Path) -> dict:
    page = path.read_text(encoding="utf-8").split("<body>")[1]
    cells = {k.strip(): v.strip() for k, v in re.findall(r"<tr><th>(.*?)</th><td>(.*?)</td></tr>", page)}
    bars = [(html.unescape(k), float(v)) for k, v in re.findall(r'<div class="bar"><span>(.*?)</span><i style="width: ([\d.]+)%', page)]
    findings = [html.unescape(x) for x in re.findall(r"<li>(.*?)</li>", page)]
    summary = html.unescape(re.search(r'<p class="summary">(.*?)</p>', page, re.DOTALL).group(1))
    unused = re.search(r"<p>Not used: (.*?)\.</p>", page)
    return {"cells": cells, "bars": bars, "findings": findings, "page": html.unescape(page), "summary": summary, "unused": re.findall(r"(?:^|, )([\w ]+) \(", unused.group(1)) if unused else []}


def check_findings(found: list[str], df: pd.DataFrame, target: str) -> None:
    months = df["InvoiceDate"].dt.to_period("M")
    for text in found:
        if m := re.fullmatch(r"(.+): (\d+) of (\d+) values are far outside the usual range, for example (.+)\.", text):
            values = df[m[1]]
            q1, q3 = np.percentile(values.dropna(), [25, 75])
            odd = values[(values < q1 - 3 * (q3 - q1)) | (values > q3 + 3 * (q3 - q1))]
            compare(f"unusual values, {m[1]}: count", m[2], len(odd))
            compare(f"unusual values, {m[1]}: rows", m[3], len(df))
            compare(f"unusual values, {m[1]}: example is one of them", m[4] in {shown_number(v) for v in odd.unique()}, True)
        elif m := re.fullmatch(r"Average (.+) (rose|fell) from (\S+) \(first 3 months\) to (\S+) \(last 3 months\)\.", text):
            order = sorted(months.unique())
            first, last = (df.loc[months.isin(some), m[1]].mean() for some in (order[:3], order[-3:]))
            compare(f"trend, {m[1]}: direction", m[2], "rose" if last > first else "fell")
            compare(f"trend, {m[1]}: first 3 months", m[3], shown_number(first))
            compare(f"trend, {m[1]}: last 3 months", m[4], shown_number(last))
        elif m := re.fullmatch(r"(.+): average (.+) is (\S+) for (.+) and (\S+) for (.+)\.", text):
            means = df.groupby(m[1])[m[2]].mean()
            compare(f"group {m[4]}: average {m[2]}", m[3], shown_number(means[m[4]]))
            compare(f"group {m[6]}: average {m[2]}", m[5], shown_number(means[m[6]]))
        else:
            ROWS.append({"figure": "finding not understood", "report": text, "recomputed": "", "verdict": "WRONG"})


def check_forecast(page: str, df: pd.DataFrame) -> None:
    """The next week's sales and the tested error, written again from their description."""
    lines = df[df["Price"] > 0]
    day = lines["InvoiceDate"].dt.normalize()
    week = (lines["Quantity"] * lines["Price"]).groupby(day.dt.to_period("W-SUN")).sum()
    week = week.reindex(pd.period_range(week.index[0], week.index[-1], freq="W-SUN"), fill_value=0.0)
    y = list(week[int(day.min().weekday() > 0):len(week) - int(day.max().weekday() < 6)])

    def guess(t: int) -> float:
        level = sum(y[t - 4:t]) / 4
        if t < 53:
            return level
        before = y[max(0, t - 56):t - 52]
        return level * min(3.0, max(0.0, y[t - 52] / (sum(before) / len(before)))) ** 0.5

    m = re.search(r"in the week from (\S+): about (\S+), probably between (\S+) and (\S+)\.", page)
    n = re.search(r"the last (\d+) weeks, the average error was (\S+),.*?the week before \((\S+)\)", page)
    if not m:
        compare("Forecast: too few weeks", "A forecast needs at least 16 full weeks" in page, len(y) < 16)
        return
    tested = range(max(4, len(y) - 40), len(y))
    errors = sorted(abs(y[t] - guess(t)) for t in tested)
    width = errors[min(int(np.ceil((len(errors) + 1) * 0.8)), len(errors)) - 1]
    last = (day.max() - pd.Timedelta(days=int(day.max().weekday()) + (7 if day.max().weekday() < 6 else 0))).date()
    compare("Forecast: week", m[1], last + pd.Timedelta(days=7))
    for label, shown, value in (("sales", m[2], guess(len(y))), ("low", m[3], max(0.0, guess(len(y)) - width) if min(y) >= 0 else guess(len(y)) - width), ("high", m[4], guess(len(y)) + width),
                                ("average error", n[2], np.mean(errors)), ("error of the week before", n[3], np.mean([abs(y[t] - y[t - 1]) for t in tested]))):
        compare(f"Forecast: {label}", shown, f"{value:,.0f}")
    compare("Forecast: tested weeks", n[1], len(errors))


def train_again(df: pd.DataFrame, target: str) -> dict:
    X = df.drop(columns=target)
    X = X.drop(columns=[c for c in X if not pd.api.types.is_numeric_dtype(X[c]) and c != "InvoiceDate" and X[c].nunique() > 40])
    when = X.pop("InvoiceDate")
    for name, values in {"year": when.dt.year, "month": when.dt.month, "day_of_week": when.dt.day_of_week}.items():
        X[f"InvoiceDate ({name})"] = values
    X = X.drop(columns=[c for c in X if X[c].nunique() < 2 and "InvoiceDate" not in c])
    y = df[target]
    text = [c for c in X if not pd.api.types.is_numeric_dtype(X[c])]

    def model(learner):
        numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        words = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        return make_pipeline(ColumnTransformer([("n", numbers, [c for c in X if c not in text]), ("w", words, text)]), learner)

    learners = {
        "Linear regression": lambda: Ridge(), "Random forest": lambda: RandomForestRegressor(200, min_samples_leaf=2, random_state=42, n_jobs=2),
        "Gradient boosting": lambda: HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, random_state=42),
    }
    start = when.sort_values().iloc[int(0.8 * len(when))]  # the app's own split, to repeat its figures: the latest 20%
    X_train, X_test, y_train, y_test = X[when < start], X[when >= start], y[when < start], y[when >= start]
    some = X_train.sample(min(len(X_train), 20_000), random_state=42)
    some = some.loc[when[some.index].sort_values(kind="stable").index]
    folds = TimeSeriesSplit(5)
    scores = {name: cross_val_score(model(make()), some, y_train[some.index], cv=folds, scoring="r2").mean() for name, make in learners.items()}
    best = max(scores, key=scores.get)
    learner = learners[best]()
    if best == "Random forest" and len(X_train) > 20_000:
        learner.set_params(max_samples=20_000)  # as the app does since the first check
    fitted = model(learner).fit(X_train, y_train)
    error, guess = y_test - fitted.predict(X_test), y_test - y_train.mean()

    import shap
    sample = X_test.sample(200, random_state=42)
    rows = fitted[0].transform(sample)
    explain = shap.LinearExplainer(fitted[1], shap.maskers.Independent(rows, max_samples=len(rows))) if best == "Linear regression" else shap.TreeExplainer(fitted[1])
    effects = pd.DataFrame(np.asarray(explain.shap_values(rows)), columns=[n.split("__", 1)[1] for n in fitted[0].get_feature_names_out()])
    owner = [n if n in X else next(c for c in text if n.startswith(f"{c}_")) for n in effects]
    drivers = effects.T.groupby(owner).sum().T.abs().mean().sort_values(ascending=False)
    return {
        "best": best, "scores": scores, "tested_on": f"the latest rows, from {start:%Y-%m-%d} (InvoiceDate)", "test_rows": len(y_test), "r2": 1 - (error**2).sum() / ((y_test - y_test.mean()) ** 2).sum(),
        "rmse": np.sqrt((error**2).mean()), "guess": np.sqrt((guess**2).mean()), "mae": error.abs().mean(), "median": error.abs().median(), "drivers": drivers,
    }


def main(number: str, target: str) -> None:
    folder = FOLDER / f"{number}-{target}"
    report = read_html(folder / "report.html")
    cells = report["cells"]
    raw = part(load_raw(), int(number)).reset_index(drop=True)
    same = raw.assign(**{c: raw[c].astype(str) for c in ("Invoice", "StockCode")})  # 536365 and "536365" are the same invoice
    repeated = same.duplicated()
    df = raw[~repeated].reset_index(drop=True)
    compare("Rows uploaded", cells["Rows uploaded"], len(raw))
    compare("Repeated rows removed", cells["Repeated rows removed"], int(repeated.sum()))
    compare("Rows left out because the target was empty", cells["Rows left out because the target was empty"], int(raw[target].isna().sum()))
    compare("Empty cells", cells["Empty cells"], int(raw.isna().sum().sum()))
    texts = [c for c in ("Invoice", "StockCode", "Description", "Country") if df[c].astype(str).nunique() > 40]
    compare("Not used", report["unused"], texts)
    check_findings(report["findings"], df, target)
    check_forecast(report["page"], df)

    again = train_again(df, target)
    f3 = "{:,.3f}".format
    compare("Best model", cells["Best model"], again["best"])
    compare("R²", cells["R²"], f3(again["r2"]))
    compare("Typical error (RMSE)", cells["Typical error (RMSE)"], f3(again["rmse"]))
    compare("Typical error when always guessing the average", cells["Typical error when always guessing the average"], f3(again["guess"]))
    compare("Rows used for the test", cells["Rows used for the test"], again["test_rows"])
    compare("Tested on", cells["Tested on"], again["tested_on"])
    if (label := "Half of the errors are smaller than") in cells:  # added after the first check
        compare(label, cells[label], f3(again["median"]))
    for name, score in again["scores"].items():
        compare(f"Cross-validation, {name}", cells[name], f3(score))
    drivers = again["drivers"]
    compare("Drivers, order", [n for n, _ in report["bars"]], list(drivers.index[:8]))
    for name, width in report["bars"]:
        compare(f"Driver bar, {name}", width, round(60 * drivers[name] / drivers.iloc[0], 1))
    first = report["summary"].splitlines()[0]
    compare("Summary, first line", first, f"{again['best']} was the best of 3 models. It explains {max(again['r2'], 0):.0%} of the differences in {target} on {again['test_rows']} rows it had never seen ({again['tested_on']}).")
    if m := re.search(r"most linked with .+: (.+)\.", report["summary"]):
        compare("Summary, main drivers", m[1], ", ".join(drivers.index[:3]))
    bullets = [line[2:] for line in report["summary"].splitlines() if line.startswith("• ")]
    compare("Summary, bullets are findings", set(bullets) <= set(report["findings"]), True)

    pdf = " ".join(" ".join(page.extract_text() for page in PdfReader(folder / "report.pdf").pages).split())
    for label in ("Best model", "R²", "Typical error (RMSE)", "Typical error when always guessing the average", "Rows used for the test"):
        compare(f"PDF: {label}", f"{label} {cells[label]}" in pdf, True)
    for name in again["scores"]:
        compare(f"PDF: {name}", f"{name}: {cells[name]}" in pdf, True)
    for text in report["findings"] + [first]:
        compare(f"PDF: {text[:40]}", text in pdf, True)

    table = pd.DataFrame(ROWS)
    table.insert(0, "report_file", f"part {number}, {target}")
    table.to_csv(folder / "check.csv", index=False)
    print(table[table["verdict"] != "ok"].to_string(index=False))
    print(f"part {number}, {target}: {len(table)} figures, {(table['verdict'] != 'ok').sum()} wrong; mean absolute error {again['mae']:.2f}, median {again['median']:.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
