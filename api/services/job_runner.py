import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import HTTPException

from api.job_store import JobStore
from api.services.plan_guard import check_row_limit
from configs.settings import JOBS_DB, OUTPUTS_DIR
from core.pipeline import Pipeline
from reporting.html_generator import HTMLReportGenerator
from reporting.pdf_generator import PDFReportGenerator
from utils.file_handler import load_dataset
from utils.logger import get_logger
from utils.serialization import to_json_safe

logger = get_logger(__name__)
job_store = JobStore(JOBS_DB)
queue = ThreadPoolExecutor(max_workers=2)  # more uploads wait here instead of overloading the server


def run_analysis_job(job_id: str, file_path: Path, target_column: str, plan: str) -> None:
    """Runs one analysis. An error is saved with the job, so the page always gets a clear answer."""
    try:
        df = load_dataset(str(file_path))
        check_row_limit(df, plan)
        report = Pipeline().run(df, target_column or df.columns[-1], lambda stage: job_store.update_status(job_id, stage))["report"]
        folder = Path(OUTPUTS_DIR) / job_id
        report["report_html_path"] = HTMLReportGenerator().generate(report, str(folder / "report.html"))
        report["report_pdf_path"] = PDFReportGenerator().generate(report, str(folder / "report.pdf"))
        job_store.complete(job_id, to_json_safe(report))
    except HTTPException as error:
        detail = error.detail
        job_store.fail(job_id, detail.get("error", str(detail)) if isinstance(detail, dict) else str(detail))
    except ValueError as error:
        job_store.fail(job_id, str(error))
    except Exception:
        logger.exception("Job %s failed", job_id)
        job_store.fail(job_id, "The file could not be analysed. Check that it is a plain table with one header row.")
    finally:
        shutil.rmtree(file_path.parent, ignore_errors=True)  # the upload is not kept
