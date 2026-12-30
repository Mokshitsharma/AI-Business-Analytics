from pathlib import Path

from jinja2 import Environment, FileSystemLoader

TEMPLATES = Path(__file__).parent / "templates"


class HTMLReportGenerator:
    """One HTML file with its styles inside, so it looks the same after it is downloaded or mailed."""

    def generate(self, report: dict, output_path: str = "data/outputs/report.html") -> str:
        page = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=True).get_template("report.html")
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(page.render(report=report, styles=(TEMPLATES / "styles.css").read_text(encoding="utf-8")), encoding="utf-8")
        return str(path)
