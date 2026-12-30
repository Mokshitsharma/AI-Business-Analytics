"""How far the app's headline R² moves with the random choice of test rows, and with a split by time. Part 1, Quantity."""

import sys
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parents[1]))
from evaluation.online_retail import load_raw  # noqa: E402
from scripts.audit_app_report import part  # noqa: E402

df = part(load_raw(), 1)
df = df[~df.astype({"Invoice": str, "StockCode": str}).duplicated()].sort_values("InvoiceDate", kind="stable")
when = df["InvoiceDate"].dt
X = df[["Price", "Customer ID"]].assign(country=df["Country"].astype("category").cat.codes, year=when.year, month=when.month, day=when.day_of_week)
y = df["Quantity"]


def score(X_train, X_test, y_train, y_test) -> str:
    model = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, random_state=42).fit(X_train, y_train)
    return f"{r2_score(y_test, model.predict(X_test)):.3f}"


for seed in range(5):
    print("random split, seed", seed, score(*train_test_split(X, y, test_size=0.2, random_state=seed)))
cut = int(0.8 * len(df))
print("first 80% of the time -> last 20%:", score(X[:cut], X[cut:], y[:cut], y[cut:]))
