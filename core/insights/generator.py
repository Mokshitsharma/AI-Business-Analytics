import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.01  # strict, because many columns are checked


def number(v: float) -> str:
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}".rstrip("0").rstrip(".")


class InsightGenerator:
    """Findings in plain sentences. A trend or a difference is listed only when it is unlikely to be chance."""

    def generate(self, df: pd.DataFrame, target: str, task: str) -> dict:
        return {"trends": self._trends(df), "anomalies": self._anomalies(df, target), "segments": self._segments(df, target, task)}

    @staticmethod
    def _measures(df: pd.DataFrame) -> pd.Index:
        return pd.Index([c for c in df.select_dtypes(include=np.number) if df[c].nunique() > 10 and not (df[c].diff().iloc[1:] == 1).all()])

    def _trends(self, df: pd.DataFrame) -> list[str]:
        dates = df.select_dtypes(include="datetime").columns
        if dates.empty:
            return []
        months = df[dates[0]].dt.to_period("M")
        found = []
        for column in self._measures(df):
            monthly = df.groupby(months)[column].mean().dropna()
            if len(monthly) < 6:
                continue
            strength, p = stats.spearmanr(np.arange(len(monthly)), monthly)
            first, last = monthly.iloc[:3].mean(), monthly.iloc[-3:].mean()
            if p < ALPHA and first > 0:
                word = "rose" if strength > 0 else "fell"
                found.append(f"Average {column} {word} from {number(first)} (first 3 months) to {number(last)} (last 3 months).")
        return found

    def _anomalies(self, df: pd.DataFrame, target: str) -> list[str]:
        found = []
        for column in self._measures(df):
            q1, q3 = df[column].quantile([0.25, 0.75])
            low, high = q1 - 3 * (q3 - q1), q3 + 3 * (q3 - q1)
            odd = df[column][(df[column] < low) | (df[column] > high)]
            if q3 > q1 and len(odd):
                found.append((len(odd), f"{column}: {len(odd)} of {len(df)} values are far outside the usual range, for example {number(odd.iloc[0])}."))
        return [text for _, text in sorted(found, reverse=True)]

    def _segments(self, df: pd.DataFrame, target: str, task: str) -> list[str]:
        if task == "classification":
            counts = df[target].astype(str).value_counts()
            if len(counts) != 2:
                return []
            event = counts.index[-1]  # the rarer answer is the interesting one
            value, show = (df[target].astype(str) == event).astype(float), lambda v: f"{v:.0%}"
            label = f"{target} = {event}"
        else:
            value, show, label = df[target].astype(float), number, f"average {target}"

        columns = [c for c in df.columns.drop(target) if not pd.api.types.is_datetime64_any_dtype(df[c]) and 2 <= df[c].nunique() <= 20]
        found = []
        for column in columns:
            groups = {name: g for name, g in value.groupby(df[column]) if len(g) >= max(10, 0.02 * len(df))}
            if len(groups) < 2 or value.nunique() < 2:
                continue
            p = stats.kruskal(*groups.values()).pvalue
            if not p < ALPHA:
                continue
            means = pd.Series({name: g.mean() for name, g in groups.items()}).sort_values()
            gap = (means.iloc[-1] - means.iloc[0]) / (value.std() or 1)
            found.append((gap, f"{column}: {label} is {show(means.iloc[-1])} for {means.index[-1]} and {show(means.iloc[0])} for {means.index[0]}."))
        return [text for _, text in sorted(found, reverse=True)]
