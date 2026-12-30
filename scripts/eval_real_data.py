"""
Weekly sales forecast test on UCI Online Retail II.

  python scripts/eval_real_data.py tune    chooses the method on the earlier weeks (the last 12 are cut off first)
  python scripts/eval_real_data.py final   the 12 held-out weeks. The first run is recorded; later runs only check it

The target is fixed: MAE at least 15% lower than "same as last week".
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1]))

from evaluation import forecast as fc
from evaluation.online_retail import clean, file_hash, load_raw, weekly_sales

RESULTS = Path(__file__).parents[1] / "evaluation/results"
TARGET = 0.15
NAIVE, AVERAGE = fc.BASELINES


def series() -> tuple[pd.Series, list[dict]]:
    raw = load_raw()
    lines, audit = clean(raw)
    return weekly_sales(lines, raw["InvoiceDate"].min(), raw["InvoiceDate"].max()), audit


def tune() -> None:
    if (RESULTS / "final.json").exists():
        sys.exit("The final weeks have been used. Tuning again would make them part of the tuning.")
    sales, audit = series()
    early = sales.iloc[:-fc.HOLDOUT]  # nothing below this line can see the last 12 weeks
    methods = fc.BASELINES | fc.candidates()
    table = fc.rolling(methods, early, fc.WARM_UP, jobs=4)
    actual = early.loc[table.index]
    scores = {name: fc.mae(actual, table[name]) for name in methods}
    chosen = min(fc.candidates(), key=scores.get)
    result = {
        "data_sha256": file_hash(), "cleaning": audit, "first_week": str(sales.index[0].date()), "weeks": len(sales),
        "tuning_weeks": [str(table.index[0].date()), str(table.index[-1].date()), len(table)],
        "chosen": chosen, "improvement": 1 - scores[chosen] / scores[NAIVE],
        "interval_half_width": fc.interval_width(actual - table[chosen]),
        "mae": dict(sorted(scores.items(), key=lambda item: item[1])),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "tuning.json").write_text(json.dumps(result, indent=2) + "\n")
    out = table[[NAIVE, AVERAGE, chosen]].assign(actual=actual).round(2)
    out.to_csv(RESULTS / "tuning_weeks.csv")
    print(json.dumps(result, indent=2))


def final() -> None:
    tuning = json.loads((RESULTS / "tuning.json").read_text())
    if tuning["data_sha256"] != file_hash():
        sys.exit("The data file is not the one the method was tuned on.")
    sales, _ = series()
    chosen, half = tuning["chosen"], tuning["interval_half_width"]
    methods = fc.BASELINES | {chosen: fc.candidates()[chosen]}
    table = fc.rolling(methods, sales, len(sales) - fc.HOLDOUT)
    actual = sales.loc[table.index]
    scores = {name: fc.mae(actual, table[name]) for name in methods}
    errors = table.rsub(actual, axis=0)
    weeks = pd.DataFrame({
        "actual": actual, "forecast": table[chosen], "low_95": (table[chosen] - half).clip(lower=0), "high_95": table[chosen] + half,
        "last_week": table[NAIVE], "average_4": table[AVERAGE],
        "error": errors[chosen], "last_week_error": errors[NAIVE], "average_4_error": errors[AVERAGE],
    }).round(2)
    improvement = 1 - scores[chosen] / scores[NAIVE]
    result = {
        "data_sha256": tuning["data_sha256"], "chosen": chosen, "weeks": [str(actual.index[0].date()), str(actual.index[-1].date()), len(actual)],
        "mae": scores, "target": TARGET, "improvement": improvement, "improvement_vs_4_week_average": 1 - scores[chosen] / scores[AVERAGE],
        "passed": improvement >= TARGET, "ci_vs_last_week": fc.bootstrap(errors, chosen, NAIVE), "ci_vs_4_week_average": fc.bootstrap(errors, chosen, AVERAGE),
        "weeks_better_than_last_week": int((errors[chosen].abs() < errors[NAIVE].abs()).sum()),
        "actual_inside_interval": int(actual.between(weeks["low_95"], weeks["high_95"]).sum()),
    }
    path = RESULTS / "final.json"
    if path.exists():
        recorded = json.loads(path.read_text())
        same = recorded["chosen"] == chosen and all(abs(recorded["mae"][k] - v) < 0.01 for k, v in scores.items())
        print(json.dumps(recorded, indent=2))
        print(pd.read_csv(RESULTS / "final_weeks.csv").to_string(index=False))
        sys.exit(0 if same else "This run differs from the recorded final result.")
    path.write_text(json.dumps(result, indent=2) + "\n")
    weeks.to_csv(RESULTS / "final_weeks.csv")
    print(json.dumps(result, indent=2))
    print(weeks.to_string())


if __name__ == "__main__":
    stages = {"tune": tune, "final": final}
    if len(sys.argv) != 2 or sys.argv[1] not in stages:
        sys.exit(__doc__)
    stages[sys.argv[1]]()
