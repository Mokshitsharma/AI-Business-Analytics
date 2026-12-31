import numpy as np
import pandas as pd
import pytest

from core.features.engineer import FeatureEngineer
from core.insights.generator import InsightGenerator
from core.models import trainer
from core.models.trainer import ModelTrainer, detect_task
from core.pipeline import Pipeline
from core.preprocessing.cleaner import DataCleaner
from llm.summarizer import LLMSummarizer
from reporting.html_generator import HTMLReportGenerator
from reporting.pdf_generator import PDFReportGenerator
from utils.file_handler import load_dataset


def test_cleaning_reports_the_raw_data_and_never_guesses_the_target(shop):
    dirty = pd.concat([shop, shop.head(3)], ignore_index=True)
    dirty.loc[10:14, "bought"] = None
    dirty.loc[20:29, "visits"] = np.nan
    clean, quality = DataCleaner().clean(dirty, "bought")
    assert (quality["duplicate_rows"], quality["rows_without_target"], quality["missing_values"]["visits"]) == (3, 5, 10)
    assert len(clean) == 395 and clean["bought"].notna().all()
    assert pd.api.types.is_datetime64_any_dtype(clean["date"])


def test_ids_and_free_text_are_left_out(shop):
    shop["note"] = [f"text {i}" for i in range(len(shop))]
    features = FeatureEngineer()
    X, _ = features.split(DataCleaner().clean(shop, "bought")[0], "bought")
    assert set(features.dropped) == {"order_no", "note"}
    assert "date (month)" in X and "visits" in X


@pytest.mark.parametrize("values, task", [
    (["a", "b", "a"], "classification"), ([0, 1, 1], "classification"), ([True, False, True], "classification"),
    ([1.5, 2.5, 3.5], "regression"), (list(range(50)), "regression"),
])
def test_task(values, task):
    assert detect_task(pd.Series(values)) == task


def test_classification_finds_the_real_drivers(shop):
    report = Pipeline().run(shop.drop(columns="amount"), "bought")["report"]
    m = report["metrics"]
    assert m["accuracy"] > m["baseline_accuracy"] and m["roc_auc"] > 0.65
    assert len(m["models"]) == 3 and m["models"][m["best_model"]] == max(m["models"].values())
    assert set(list(report["explanations"]["global_importance"])[:2]) == {"channel", "visits"}
    assert any(text.startswith("channel: bought") for text in report["insights"]["segments"])


def test_regression_with_empty_cells(shop):
    shop.loc[::7, "visits"] = np.nan
    shop.loc[::9, "channel"] = None
    m = Pipeline().run(shop.drop(columns="bought"), "amount")["report"]["metrics"]
    assert m["r2_score"] > 0.6 and m["rmse"] < 0.7 * m["baseline_rmse"]


def test_random_data_is_called_unpredictable(shop):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(size=300), "b": rng.choice(["x", "y"], 300), "y": rng.normal(size=300)})
    report = Pipeline().run(df, "y")["report"]
    assert "do not base decisions" in LLMSummarizer.plain_summary(report)
    assert report["insights"]["segments"] == []


def test_trend_uses_dates_not_row_order(shop):
    shop["amount"] = 100 + np.arange(len(shop))
    clean, _ = DataCleaner().clean(shop.sample(frac=1, random_state=1), "bought")
    assert any("Average amount rose" in text for text in InsightGenerator().generate(clean, "bought", "classification")["trends"])


@pytest.mark.parametrize("target, message", [("order_no", None), ("nothing", "not found"), ("same", "at least two values"), ("name", "different values")])
def test_bad_targets_get_a_clear_message(shop, target, message):
    shop["same"], shop["name"] = "x", [f"n{i}" for i in range(len(shop))]
    if message is None:
        assert Pipeline().run(shop, target)["report"]["task_type"] == "regression"
    else:
        with pytest.raises(ValueError, match=message):
            Pipeline().run(shop, target)


def test_too_few_rows(shop):
    with pytest.raises(ValueError, match="At least 20 rows"):
        ModelTrainer().train(shop[["visits"]].head(12), shop["amount"].head(12))


def test_reports_survive_strange_text(shop, tmp_path):
    shop = shop.rename(columns={"channel": "<b>₹ channel & co</b>"})
    report = Pipeline().run(shop, "amount")["report"]
    html = open(HTMLReportGenerator().generate(report, str(tmp_path / "r.html")), encoding="utf-8").read()
    assert "<b>₹" not in html and "&lt;b&gt;₹ channel" in html
    assert ".container" in html  # styles are inside the file
    assert open(PDFReportGenerator().generate(report, str(tmp_path / "r.pdf")), "rb").read(4) == b"%PDF"


def test_every_excel_sheet_with_the_same_columns_is_read(shop, tmp_path):
    path = str(tmp_path / "years.xlsx")
    with pd.ExcelWriter(path) as book:
        shop.head(150).to_excel(book, sheet_name="2024", index=False)
        shop.tail(250).to_excel(book, sheet_name="2025", index=False)
        pd.DataFrame({"note": ["checked"]}).to_excel(book, sheet_name="notes", index=False)
    df = load_dataset(path)
    assert df["order_no"].tolist() == shop["order_no"].tolist() and list(df.columns) == list(shop.columns)


def test_trees_of_a_big_forest_stay_small_enough_to_explain(shop, monkeypatch):
    monkeypatch.setattr(trainer, "TREE_ROWS", 100)
    monkeypatch.setitem(trainer.MODELS, "regression", {"Random forest": trainer.MODELS["regression"]["Random forest"]})
    model = ModelTrainer().train(shop[["visits", "noise"]], shop["amount"])["model"]["model"]
    assert model.max_samples == 100 and all(tree.tree_.weighted_n_node_samples[0] == 100 for tree in model.estimators_)


def test_rows_with_dates_are_tested_on_the_latest_ones(shop):
    X, when = shop[["visits", "noise"]], pd.to_datetime(shop["date"]).sample(frac=1, random_state=3).set_axis(range(400)).rename("date")
    y = pd.Series(np.where(when >= when.sort_values().iloc[320], 500.0, 100.0) + shop["visits"])  # everything changes at the end
    result = ModelTrainer().train(X, y, when)
    start = when.sort_values().iloc[320]
    assert (when[result["X_test"].index] >= start).all() and result["metrics"]["test_rows"] == 80
    assert result["metrics"]["tested_on"] == f"the latest rows, from {start:%Y-%m-%d} (date)"
    assert result["metrics"]["r2_score"] < 0 < ModelTrainer().train(X, y)["metrics"]["rmse"]  # the change is not hidden
    y2 = y.copy()
    y2[when >= start] = -1e6  # later rows must not reach the choice of the model or the model
    again = ModelTrainer().train(X, y2, when)
    assert again["metrics"]["models"] == result["metrics"]["models"] and (again["predicted"] == result["predicted"]).all()


@pytest.mark.parametrize("dates", ["one day", "half empty", "event only at the end"])
def test_random_rows_when_the_dates_give_no_fair_test(shop, dates):
    when, y = pd.to_datetime(shop["date"]), shop["amount"]
    if dates == "one day":
        when = pd.Series(when[0], index=when.index)
    elif dates == "half empty":
        when = when.where(when.index % 2 == 0)
    else:
        y = pd.Series(np.where(shop.index >= 330, "yes", "no"))
    assert ModelTrainer().train(shop[["visits", "noise"]], y, when.rename("date"))["metrics"]["tested_on"] == "random rows"


def test_dated_classification_through_the_pipeline(shop):
    m = Pipeline().run(shop.drop(columns="amount"), "bought")["report"]["metrics"]
    assert m["tested_on"].startswith("the latest rows, from 2025-11") and np.isfinite(m["cv_score"])


def test_one_huge_miss_does_not_hide_the_usual_error(shop):
    shop.loc[::40, "amount"] = 50_000
    m = ModelTrainer().train(shop[["visits", "noise"]], shop["amount"])["metrics"]
    assert m["median_error"] < m["rmse"] / 2
