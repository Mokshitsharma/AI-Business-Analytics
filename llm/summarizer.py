from llm.client import LLMClient
from llm.prompt_templates import build_summary_prompt
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMSummarizer:
    """The executive summary: from Gemini, or from the measured findings when Gemini is not available."""

    def summarize(self, report: dict) -> str:
        try:
            if text := LLMClient().generate(build_summary_prompt(report)):
                return text
        except Exception as error:
            logger.info("Summary written without Gemini: %s", error)
        return self.plain_summary(report)

    @staticmethod
    def plain_summary(report: dict) -> str:
        m, target = report["metrics"], report["target_column"]
        if report["task_type"] == "classification":
            better = m["accuracy"] > m["baseline_accuracy"] or m.get("roc_auc", 0) > 0.6
            result = f"is right for {m['accuracy']:.0%} of the {m['test_rows']} rows it had never seen; always guessing the most common answer gives {m['baseline_accuracy']:.0%}"
        else:
            better = m["r2_score"] > 0.05
            result = f"explains {max(m['r2_score'], 0):.0%} of the differences in {target} on {m['test_rows']} rows it had never seen"
        if m["tested_on"] != "random rows":
            result += f" ({m['tested_on']})"
        lines = [f"{m['best_model']} was the best of {len(m['models'])} models. It {result}."]
        if better and m.get("roc_auc") and m["accuracy"] <= m["baseline_accuracy"]:
            lines.append(f"Use it to rank rows, not for a yes or no: it puts the right one of two rows first {m['roc_auc']:.0%} of the time.")
        if not better:
            lines.append(f"The other columns do not predict {target} well, so do not base decisions on this model.")
        drivers = list(report["explanations"].get("global_importance", {}))[:3]
        if drivers and better:
            lines.append(f"The columns most linked with {target}: {', '.join(drivers)}.")
        if text := (report.get("forecast") or {}).get("text"):
            lines += text[:2]
        findings = [text for kind in ("segments", "trends", "anomalies") for text in report["insights"][kind][:3]]
        return "\n".join(lines + ([""] + [f"• {text}" for text in findings] if findings else []))
