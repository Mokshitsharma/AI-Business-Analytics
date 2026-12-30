import inspect

import numpy as np
import pandas as pd
import pytest

from evaluation import forecast as fc
from evaluation.online_retail import COLUMNS, clean, weekly_sales


@pytest.fixture
def sales() -> pd.Series:
    rng = np.random.default_rng(0)
    weeks = pd.date_range("2010-01-04", periods=70, freq="7D")
    return pd.Series(1000 + 300 * np.sin(np.arange(70) / 8) + rng.normal(0, 50, 70), index=weeks)


def lines(*rows) -> pd.DataFrame:
    base = {"Invoice": 1, "StockCode": 10001, "Description": "mug", "Quantity": 2, "InvoiceDate": "2010-01-05", "Price": 5.0, "Customer ID": 7.0, "Country": "UK"}
    df = pd.DataFrame([base | row for row in rows])[COLUMNS]
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


ALL = fc.BASELINES | fc.candidates()


@pytest.mark.parametrize("name", ALL)
def test_no_leakage_later_weeks_never_change_a_forecast(sales, name):
    """Replace this week and every later one with nonsense: the forecast made before them must stay the same."""
    cut = 66
    changed = sales.copy()
    changed.iloc[cut:] = -1e9
    one = {name: ALL[name]}
    before, after = fc.rolling(one, sales.iloc[:cut + 1], cut), fc.rolling(one, changed.iloc[:cut + 1], cut)
    pd.testing.assert_frame_equal(before, after)
    whole = fc.rolling(one, sales, cut)  # knowing how long the series goes on must not matter either
    assert whole.iloc[0, 0] == pytest.approx(before.iloc[0, 0], rel=1e-9)
    changed = sales.copy()
    changed.iloc[:cut] *= 3
    assert fc.rolling(one, changed.iloc[:cut + 1], cut).iloc[0, 0] != before.iloc[0, 0]  # the check above can fail


def test_the_leakage_check_catches_a_cheater(sales):
    seen = []
    fc.rolling({"spy": lambda history, week: seen.append((history.index[-1], week)) or 0.0}, sales, 60)
    assert seen and all(last == week - pd.Timedelta(days=7) for last, week in seen)


def test_later_rows_never_change_the_sales_of_earlier_weeks():
    """Cleaning is part of the features: a cancellation or a repeat next month must not rewrite this month."""
    raw = lines({}, {"InvoiceDate": "2010-01-12"}, {"Invoice": "C9", "Quantity": -2, "InvoiceDate": "2010-01-20"}, {"InvoiceDate": "2010-01-12"}, {"InvoiceDate": "2010-01-27"})
    full = weekly_sales(clean(raw)[0], pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-31"))
    known = raw[raw["InvoiceDate"] < "2010-01-18"]
    early = weekly_sales(clean(known)[0], pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-17"))
    assert early.tolist() == full.iloc[:2].tolist() == [10, 10]
    assert full.tolist() == [10, 10, -10, 10]


def test_no_random_split_in_the_forecast():
    assert not any(word in inspect.getsource(fc) for word in ("train_test_split", "KFold", "shuffle", ".sample("))


def test_cleaning_rules():
    raw = lines(
        {}, {}, {"Invoice": 2, "Customer ID": None}, {"Invoice": "C3", "Quantity": -1}, {"Invoice": 4, "Price": 0}, {"Invoice": "A5", "Price": -50},
        {"Invoice": 6, "StockCode": "POST"}, {"Invoice": 7, "Quantity": -3}, {"Invoice": "C8", "Quantity": 3}, {"Invoice": 9, "StockCode": "85123a"},
    )
    kept, audit = clean(raw)
    assert kept["Invoice"].tolist() == ["1", "2", "C3", "9"] and kept["value"].sum() == 25
    assert [a["rows"] for a in audit] == [0, 1, 2, 1, 1, 1, 1, 1]


def test_only_full_weeks_and_no_invented_sales():
    raw = clean(lines({"InvoiceDate": "2010-01-06"}, {"InvoiceDate": "2010-01-12"}, {"InvoiceDate": "2010-01-20"}))[0]
    assert weekly_sales(raw, pd.Timestamp("2010-01-06"), pd.Timestamp("2010-01-20")).to_dict() == {pd.Timestamp("2010-01-11"): 10}
    with pytest.raises(SystemExit, match="data is missing"):
        weekly_sales(raw, pd.Timestamp("2010-01-04"), pd.Timestamp("2010-01-31"))


def test_improvement_interval(sales):
    errors = pd.DataFrame({"model": np.full(12, 50.0), "naive": np.full(12, 100.0)})
    assert fc.bootstrap(errors, "model", "naive")["improvement"] == [0.5, 0.5]
