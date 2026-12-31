import shutil
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from api.services.file_handler import save_upload, validate_file
from api.services.job_runner import job_store, queue, run_analysis_job
from api.services.plan_guard import PLAN_LIMITS, get_caller
from utils.file_handler import load_dataset
from utils.serialization import to_json_safe

router = APIRouter()


@router.post("/columns")
def read_columns(request: Request, file: UploadFile = File(...)):
    """The columns and first rows, so the user can choose the target of any file type."""
    plan, _ = get_caller(request)
    path, _ = save_upload(file, validate_file(file, plan))
    try:
        df = load_dataset(str(path))
    except Exception:
        raise HTTPException(400, "The file could not be read. Check that it is a plain table with one header row.") from None
    finally:
        shutil.rmtree(path.parent, ignore_errors=True)
    head = df.head(5).astype(object).where(df.head(5).notna(), "")
    return {"columns": list(df.columns), "rows": to_json_safe(head.values.tolist()), "row_count": len(df)}


@router.post("/upload")
def upload_file(request: Request, file: UploadFile = File(...), target_column: str = Form("")):
    plan, owner = get_caller(request)
    limit = PLAN_LIMITS[plan]["analyses_per_month"]
    if limit >= 0 and job_store.used_this_month(owner) >= limit:
        raise HTTPException(403, {"error": f"The '{plan}' plan includes {limit} analyses in 30 days", "upgrade_to": "starter" if plan == "free" else "pro"})
    path, digest = save_upload(file, validate_file(file, plan))
    digest = f"{digest}:{target_column}:2"  # 2: reports made before the test on later rows and the forecast are not reused
    job_id = job_store.create_job(owner, plan, digest)

    known = job_store.find_result(digest)
    if known and known["row_count"] <= PLAN_LIMITS[plan]["max_rows"] and Path(known["report_pdf_path"]).exists():
        shutil.rmtree(path.parent, ignore_errors=True)
        job_store.complete(job_id, known)
    else:
        queue.submit(run_analysis_job, job_id, path, target_column, plan)
    return {"job_id": job_id, "message": "Analysis started", "poll_url": f"/jobs/{job_id}/status"}
