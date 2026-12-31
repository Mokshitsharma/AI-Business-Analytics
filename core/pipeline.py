from collections.abc import Callable

import pandas as pd

from core.eda.analyzer import EDAAnalyzer
from core.features.engineer import FeatureEngineer
from core.forecast.weekly import WeeklyForecast, sentences
from core.insights.generator import InsightGenerator
from core.models.trainer import ModelTrainer
from core.preprocessing.cleaner import DataCleaner
from core.xai.shap_explainer import ShapExplainer
from llm.summarizer import LLMSummarizer
from utils.logger import get_logger

logger = get_logger(__name__)


class Pipeline:
    """Clean -> explore -> compare models -> explain -> find insights -> write the summary."""

    def run(self, df: pd.DataFrame, target_column: str, on_stage: Callable[[str], None] = lambda stage: None) -> dict:
        on_stage("cleaning")
        uploaded = df
        df, quality = DataCleaner().clean(df, target_column)

        on_stage("analyzing")
        eda = EDAAnalyzer().analyze(df) | {"data_quality": quality}

        on_stage("modeling")
        features = FeatureEngineer()
        X, y = features.split(df, target_column)
        dates = df.drop(columns=target_column).select_dtypes(include=["datetime", "datetimetz"])
        trained = ModelTrainer().train(X, y, dates.iloc[:, 0] if len(dates.columns) else None)

        on_stage("explaining")
        try:
            explanations = ShapExplainer().explain(trained["model"], trained["X_test"])
        except Exception as error:  # the report is still useful without this part
            logger.warning("SHAP explanation failed: %s", error)
            explanations = {"error": str(error)}

        on_stage("generating_insights")
        insights = InsightGenerator().generate(df, target_column, trained["task_type"])
        try:
            forecast = WeeklyForecast().run(uploaded)
        except Exception as error:  # the report is still useful without this part
            logger.warning("Forecast failed: %s", error)
            forecast = None

        on_stage("generating_report")
        report = {
            "target_column": target_column,
            "task_type": trained["task_type"],
            "row_count": len(df),
            "column_count": len(df.columns),
            "columns_not_used": features.dropped,
            "metrics": trained["metrics"],
            "insights": insights,
            "forecast": forecast and forecast | {"text": sentences(forecast)},
            "eda": eda,
            "explanations": explanations,
        }
        report["executive_summary"] = LLMSummarizer().summarize(report)
        return {"model": trained["model"], "report": report}
