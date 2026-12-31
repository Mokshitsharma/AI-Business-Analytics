import numpy as np
import pandas as pd
import pytest

from core.forecast.weekly import WeeklyForecast, chosen, find_columns, sentences, weekly_totals
from core.pipeline import Pipeline
from evaluation import forecast as fc
from reporting.html_generator import HTMLReportGenerator
from reporting.pdf_generator import PDFReportGenerator


def orders(weeks: int, days=range(7), start="2024-01-01", **columns) -> pd.DataFrame:
    dates = [pd.Timestamp(start) + pd.Timedelta(days=7 * w + d) for w in range(weeks) for d in days]
    return pd.DataFrame({"order_id": range(len(dates)), "date": [f"{d:%Y-%m-%d}" for d in dates], "quantity": 2, "unit_price": 5.0} | columns)


def test_the_app_uses_the_method_that_was_tested():
    rng = np.random.default_rng(4)
    history = pd.Series(1000 + 300 * np.sin(np.arange(90) / 8) + rng.normal(0, 50, 90), index=pd.date_range("2010-01-04", periods=90, freq="7D"))
    tested = fc.candidates()["seasonal weeks=4 strength=0.5 smooth=1"]
    for t in (10, 53, 60, 89):
        assert chosen(history.iloc[:t], history.index[t]) == tested(history.iloc[:t], history.index[t])


@pytest.mark.parametrize("columns, found", [
    (["Quantity", "UnitPrice"], ["Quantity", "UnitPrice"]), (["net_sales", "qty", "price"], ["net_sales"]), (["Total Amount"], ["Total Amount"]),
    (["units_sold", "price"], ["units_sold", "price"]), (["price"], None), (["salesperson_age"], None), (["sales_tax"], None), (["discount amount"], None),
])
def test_sales_columns_are_found_by_name(columns, found):
    df = pd.DataFrame({"when": pd.to_datetime(["2024-01-01", "2024-01-02"])} | {c: [1.0, 2.0] for c in columns})
    assert find_columns(df) == (("when", found) if found else None)
    assert find_columns(df.drop(columns="when")) is None


def test_steady_sales_with_returns_and_corrections():
    df = orders(20)
    extra = pd.DataFrame({"order_id": [900, 901], "date": ["2024-05-15", "2024-05-16"], "quantity": [-1, 7000], "unit_price": [5.0, 0.0]})
    f = WeeklyForecast().run(pd.concat([df, extra, df.head(5)]))  # 5 repeated rows
    assert f["week"] == "2024-05-20" and f["weeks"] == 20 and f["tested_weeks"] == 16 and not f["uses_last_year"]
    assert f["forecast"] == pytest.approx((3 * 70 + 65) / 4)  # the return is subtracted in its week, the free correction is not a sale


@pytest.mark.parametrize("days, last, weeks, week", [
    (range(7), None, 20, "2024-05-20"), (range(7), 3, 19, "2024-05-13"),  # a half week at the end is not taken for a bad week
    (range(6), None, 20, "2024-05-20"),  # closed on Sundays: Saturday ends the week
])
def test_only_full_weeks_count(days, last, weeks, week):
    df = orders(20, days)
    f = WeeklyForecast().run(df if last is None else df.iloc[:-last])
    assert (f["weeks"], f["week"], round(f["forecast"])) == (weeks, week, 10 * len(days))


def test_first_partial_week_is_left_out():
    when = pd.Series(pd.date_range("2024-01-04", "2024-03-03"))  # Thursday to Sunday
    totals = weekly_totals(when, pd.Series(1.0, index=when.index))
    assert totals.index[0] == pd.Timestamp("2024-01-08") and (totals == 7).all()


def test_too_little_data_is_said_plainly():
    assert "at least 16 full weeks of sales; there are 9" in sentences(WeeklyForecast().run(orders(9)))[0]
    monthly = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=36, freq="MS"), "sales": 100.0 + np.arange(36)})
    assert "too many for a weekly forecast" in sentences(WeeklyForecast().run(monthly))[0]
    assert WeeklyForecast().run(pd.DataFrame({"name": ["a", "b"], "sales": [1, 2]})) is None and sentences(None) == []


def test_a_method_that_does_not_help_says_so():
    walk = 1000 + np.repeat(np.cumsum(np.r_[0, np.full(29, 50.0)]), 7)  # steady growth: last week is the better guess
    text = " ".join(sentences(WeeklyForecast().run(orders(30, quantity=1, unit_price=walk))))
    assert "not better than" in text and "Do not rely on it" in text


def test_forecast_is_in_both_reports(tmp_path):
    from pypdf import PdfReader
    rng = np.random.default_rng(2)
    df = orders(30, channel=rng.choice(["web", "store"], 210), unit_price=rng.uniform(4, 6, 210).round(2))
    report = Pipeline().run(df, "unit_price")["report"]
    text = report["forecast"]["text"][0]
    assert text.startswith("Sales (quantity x unit_price) in the week from 2024-07-29: about ") and text in report["executive_summary"]
    assert text in open(HTMLReportGenerator().generate(report, str(tmp_path / "r.html")), encoding="utf-8").read()
    pdf = " ".join(" ".join(p.extract_text() for p in PdfReader(PDFReportGenerator().generate(report, str(tmp_path / "r.pdf"))).pages).split())
    assert text in pdf
