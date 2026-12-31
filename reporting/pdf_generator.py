from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table

LABELS = {
    "best_model": "Best model", "accuracy": "Accuracy", "baseline_accuracy": "Accuracy when always guessing the most common answer",
    "f1_score": "F1 (weighted)", "roc_auc": "ROC-AUC", "r2_score": "R²", "rmse": "Typical error (RMSE)", "median_error": "Half of the errors are smaller than",
    "baseline_rmse": "Typical error when always guessing the average", "test_rows": "Rows used for the test", "tested_on": "Tested on",
}


def text(value) -> str:
    """The built-in PDF fonts know Western characters only."""
    value = f"{value:,.3f}" if isinstance(value, float) else str(value)
    return escape(value.replace("₹", "Rs ").encode("cp1252", "replace").decode("cp1252"))


class PDFReportGenerator:
    def generate(self, report: dict, output_path: str = "data/outputs/report.pdf") -> str:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        styles = getSampleStyleSheet()
        story = []

        def add(content, style="BodyText"):
            story.append(Paragraph(text(content), styles[style]))

        add(f"What drives {report['target_column']}", "Title")
        for line in report["executive_summary"].splitlines():
            add(line) if line.strip() else story.append(Spacer(1, 6))

        add("Model", "Heading2")
        metrics = report["metrics"]
        story.append(Table([[label, text(metrics[key])] for key, label in LABELS.items() if key in metrics], hAlign="LEFT"))
        add("Models compared (cross-validation)", "Heading3")
        for name, score in sorted(metrics["models"].items(), key=lambda item: -item[1]):
            add(f"{name}: {score:.3f}")

        drivers = list(report["explanations"].get("global_importance", {}).items())[:8]
        if drivers:
            add("What drives the prediction", "Heading2")
            chart, top = Drawing(440, 18 * len(drivers)), drivers[0][1] or 1
            for i, (name, value) in enumerate(drivers):
                y = 18 * (len(drivers) - 1 - i)
                chart.add(String(0, y + 4, name.encode("cp1252", "replace").decode("cp1252")[:30], fontSize=9))
                chart.add(Rect(170, y + 2, 260 * value / top, 10, fillColor=HexColor("#1f8a7a"), strokeWidth=0))
            story.append(chart)

        if report.get("forecast"):
            add("Sales next week", "Heading2")
            for line in report["forecast"]["text"]:
                add(line)

        for kind, items in report["insights"].items():
            if items:
                add(kind.capitalize(), "Heading2")
                for item in items[:10]:
                    add(f"• {item}")
        SimpleDocTemplate(output_path, title=f"What drives {report['target_column']}").build(story)
        return output_path
