"""Online Retail II: loading, cleaning rules and weekly net sales. The rules are explained in docs/REAL_DATA_EVAL.md."""

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

RAW = Path(__file__).parents[1] / "data/raw/online_retail_II.xlsx"
SHEETS = ["Year 2009-2010", "Year 2010-2011"]
COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
PRODUCT = r"^(?:\d{5}|DCGS)"  # everything else is postage, fees, manual entries, samples or tests


def file_hash(path: Path = RAW) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sheet(path: Path, name: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=name)


def load_raw(path: Path = RAW) -> pd.DataFrame:
    """Both sheets in file order. Stops when the file is not the one this evaluation was written for."""
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python scripts/download_online_retail.py")
    cache = path.with_name(f"{file_hash(path)[:16]}.pkl")  # reading the workbook takes minutes
    if cache.exists():
        return pd.read_pickle(cache)
    with ProcessPoolExecutor(2) as pool:
        parts = list(pool.map(_sheet, [path] * 2, SHEETS))
    for name, part in zip(SHEETS, parts, strict=True):
        if list(part.columns) != COLUMNS:
            raise SystemExit(f"Unexpected columns in sheet '{name}': {list(part.columns)}")
    df = pd.concat(parts, keys=SHEETS, names=["sheet", None]).reset_index(level="sheet").reset_index(drop=True)
    df.to_pickle(cache)
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Applies the rules in order. Returns the sales lines, and how many rows and pounds each rule touched."""
    df = raw[COLUMNS].copy()
    for column in ("Invoice", "StockCode"):  # Excel mixes numbers and text
        df[column] = df[column].astype(str).str.strip().str.upper()
    df["value"] = df["Quantity"] * df["Price"]
    audit = []

    def rule(name: str, hit: pd.Series, action: str) -> None:
        nonlocal df
        audit.append({"rule": name, "action": action, "rows": int(hit.sum()), "value": round(float(df.loc[hit, "value"].sum()), 2)})
        if action == "removed":
            df = df[~hit]

    empty = df[["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]].isna().any(axis=1)
    rule("Required cell empty", empty, "removed")
    rule("Exact repeat of an earlier row", df.duplicated(COLUMNS), "removed")
    rule("Price zero or negative", df["Price"] <= 0, "removed")
    rule("Not a product (postage, fees, manual entries)", ~df["StockCode"].str.match(PRODUCT), "removed")
    cancelled = df["Invoice"].str.startswith("C")
    rule("Negative quantity without a cancellation invoice", (df["Quantity"] <= 0) & ~cancelled, "removed")
    cancelled = df["Invoice"].str.startswith("C")
    rule("Cancellation with a positive quantity", (df["Quantity"] > 0) & cancelled, "removed")
    rule("Cancellation", df["Invoice"].str.startswith("C"), "kept, subtracted in the week it was issued")
    rule("Customer ID missing", df["Customer ID"].isna(), "kept, the sale is real and the ID is not used")
    return df.reset_index(drop=True), audit


def weekly_sales(lines: pd.DataFrame, first: pd.Timestamp, last: pd.Timestamp) -> pd.Series:
    """Net sales per full Monday-Sunday week inside [first, last]. The index is the Monday."""
    start = first.normalize() + pd.Timedelta(days=(-first.weekday()) % 7)
    end = last.normalize() - pd.Timedelta(days=last.weekday())  # Monday of the last week, which is full only on its Sunday
    if last.weekday() != 6:
        end -= pd.Timedelta(days=7)
    monday = lines["InvoiceDate"].dt.normalize() - pd.to_timedelta(lines["InvoiceDate"].dt.day_of_week, unit="D")
    weeks = pd.date_range(start, end, freq="7D", name="week")
    found = lines.groupby(monday)["value"].sum().reindex(weeks)
    for week in found.index[found.isna()]:
        if not (week.month == 12 and week.day >= 22):  # the shop closes between Christmas and New Year
            raise SystemExit(f"No sales in the week of {week.date()}: data is missing. Stopping, nothing is filled in.")
    return found.fillna(0.0).rename("net_sales")
