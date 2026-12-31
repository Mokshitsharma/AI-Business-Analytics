"""
Sales of the next week, from the dates and amounts in the uploaded table.

The method (METHOD below) won 44 tries on a real shop's sales and was then tested once on 12 later weeks: 24% less error
than "same as last week" (docs/REAL_DATA_EVAL.md). Every method gets the weeks before the one it forecasts and nothing else.
"""

import re
from collections.abc import Callable

import numpy as np
import pandas as pd

from core.preprocessing.cleaner import DataCleaner

YEAR = 52
Method = Callable[[pd.Series, pd.Timestamp], float]


def same_as_last_week(history: pd.Series, week: pd.Timestamp) -> float:
    return float(history.iloc[-1])


def average(history: pd.Series, week: pd.Timestamp, weeks: int = 4) -> float:
    return float(history.iloc[-weeks:].mean())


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


def interval_width(errors: pd.Series, level: float = 0.95) -> float:
    """Half width of the forecast interval: the conformal quantile of earlier absolute errors."""
    ordered = np.sort(errors.abs().to_numpy())
    return float(ordered[min(int(np.ceil((len(ordered) + 1) * level)), len(ordered)) - 1])


def chosen(history: pd.Series, week: pd.Timestamp) -> float:
    """Average of the last 4 weeks, moved half as much as last year moved at this time. Without last year: the average."""
    return seasonal(history, week, weeks=4, strength=0.5, smooth=1)


MIN_WEEKS = 16  # 4 to start from and 12 to test on
TESTED_WEEKS = 40  # at most
RANGE = 0.8  # share of the tested weeks whose error fits into the range shown

SALES = re.compile(r"(net |gross |total )?(sales|revenue|turnover)( amount| value| total)?|(total|sales|order|line|net) (amount|value|total)|amount")
QUANTITY = re.compile(r"quantity|qty|units( sold)?|(order(ed)?|sold) (quantity|qty)|quantity (ordered|sold)")
PRICE = re.compile(r"(unit |sales |selling )?price|price (each|per unit)")


def find_columns(df: pd.DataFrame) -> tuple[str, list[str]] | None:
    """The date column, and the sales column or the quantity and price columns. By name, because a wrong guess is worse than none."""
    dates = df.select_dtypes(include=["datetime", "datetimetz"]).columns
    if dates.empty:
        return None

    def named(pattern: re.Pattern) -> str | None:
        words = {c: re.sub(r"(?<=[a-z])(?=[A-Z])|[_\W]+", " ", str(c)).strip().lower() for c in df.select_dtypes(include=np.number)}
        return next((c for c, text in words.items() if pattern.fullmatch(text)), None)

    if sales := named(SALES):
        return dates[0], [sales]
    quantity, price = named(QUANTITY), named(PRICE)
    return (dates[0], [quantity, price]) if quantity and price else None


def weekly_totals(when: pd.Series, value: pd.Series) -> pd.Series:
    """Total per full week. The index is the Monday. The first and the last week count only if no trading day is missing."""
    day = when.dt.normalize()
    monday = day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    totals = value.groupby(monday).sum()
    open_days = day.drop_duplicates().dt.day_of_week.value_counts()
    usual = open_days.index[open_days >= 0.5 * open_days.max()]  # a shop that is closed on Sundays ends its week on Saturday
    first, last = monday.min(), monday.max()
    if day.min().day_of_week > usual.min():
        first += pd.Timedelta(days=7)
    if day.max().day_of_week < usual.max():
        last -= pd.Timedelta(days=7)
    return totals.reindex(pd.date_range(first, last, freq="7D", name="week"))


class WeeklyForecast:
    """The next week's sales with a range, and how the method did on the weeks before. None when the table has no dated sales."""

    def run(self, df: pd.DataFrame) -> dict | None:
        df = df.drop_duplicates()
        df = df.assign(**{c: DataCleaner._as_dates(df[c]) for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])})
        found = find_columns(df)
        if not found:
            return None
        date, columns = found
        df = df[[date, *columns]].dropna()
        if len(columns) == 2:
            df = df[df[columns[1]] > 0]  # a price of zero or less is a correction. A returned item has a negative quantity and is subtracted
        when = df[date].dt.tz_localize(None) if df[date].dt.tz is not None else df[date]
        info = {"date_column": date, "sales_columns": columns}
        if df.empty:
            return info | {"problem": "There are no rows with a date and an amount."}
        weeks = weekly_totals(when, df[columns].astype(float).prod(axis=1))
        empty = int(weeks.isna().sum())
        if len(weeks) < MIN_WEEKS:
            return info | {"problem": f"A forecast needs at least {MIN_WEEKS} full weeks of sales; there are {len(weeks)}."}
        if empty > 0.2 * len(weeks):
            return info | {"problem": f"{empty} of {len(weeks)} weeks have no sales, too many for a weekly forecast."}
        return info | self.forecast(weeks.fillna(0.0)) | {"weeks_without_sales": empty}

    @staticmethod
    def forecast(weeks: pd.Series) -> dict:
        tested = range(max(4, len(weeks) - TESTED_WEEKS), len(weeks))
        actual = weeks.iloc[list(tested)]

        def errors(method: Method) -> pd.Series:
            return actual - [method(weeks.iloc[:t], weeks.index[t]) for t in tested]

        ours, simple = errors(chosen), errors(same_as_last_week)
        week = weeks.index[-1] + pd.Timedelta(days=7)
        value, width = chosen(weeks, week), interval_width(ours, RANGE)
        return {
            "week": f"{week:%Y-%m-%d}", "forecast": value, "low": value - width if weeks.min() < 0 else max(value - width, 0.0), "high": value + width,
            "weeks": len(weeks), "uses_last_year": len(weeks) > YEAR, "tested_weeks": len(tested),
            "error": float(ours.abs().mean()), "error_same_as_last_week": float(simple.abs().mean()),
            "history": [[f"{w:%Y-%m-%d}", float(v)] for w, v in weeks.iloc[-26:].items()],
        }


def sentences(forecast: dict | None) -> list[str]:
    """The forecast in plain words, the same in every report. Empty when the table has no dated sales."""
    if not forecast:
        return []
    source = " x ".join(forecast["sales_columns"])
    if "problem" in forecast:
        return [f"No sales forecast from {source}: {forecast['problem']}"]
    f = forecast
    better = 1 - f["error"] / f["error_same_as_last_week"] if f["error_same_as_last_week"] else 0.0
    verdict = f"{better:.0%} less than" if better >= 0.005 else "not better than"
    lines = [
        f"Sales ({source}) in the week from {f['week']}: about {f['forecast']:,.0f}, probably between {f['low']:,.0f} and {f['high']:,.0f}.",
        f"Tested on the last {f['tested_weeks']} weeks, the average error was {f['error']:,.0f}, {verdict} expecting the same sales as the week before ({f['error_same_as_last_week']:,.0f})."
        + ("" if better >= 0.005 else " Do not rely on it."),
        "The method averages the last 4 weeks" + (" and follows half of last year's move at this time." if f["uses_last_year"] else "; with more than a year of data it would also use last year's season."),
    ]
    if f["weeks_without_sales"]:
        lines.append(f"{f['weeks_without_sales']} weeks without any sales were counted as 0.")
    return lines
