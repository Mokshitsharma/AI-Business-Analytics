import hashlib
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile

from api.services.plan_guard import PLAN_LIMITS
from configs.settings import UPLOADS_DIR

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".json"}


def validate_file(file: UploadFile, plan: str) -> str:
    """Returns the extension, or refuses the file."""
    extension = Path(file.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported file type '{extension}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
    file.file.seek(0, 2)
    size = file.file.tell()
    file.file.seek(0)
    limit = PLAN_LIMITS[plan]["max_file_size_mb"]
    if size > limit * 1024 * 1024:
        raise HTTPException(400, f"File too large ({size / 1024 / 1024:.1f}MB). Max for '{plan}' plan is {limit}MB.")
    if size == 0:
        raise HTTPException(400, "Uploaded file is empty.")
    return extension


def save_upload(file: UploadFile, extension: str) -> tuple[Path, str]:
    """Saves under a name of our own (the browser's file name could point outside the folder). Returns path and SHA-256."""
    path = Path(UPLOADS_DIR) / uuid.uuid4().hex / f"data{extension}"
    path.parent.mkdir(parents=True)
    digest = hashlib.sha256()
    with open(path, "wb") as out:
        while chunk := file.file.read(1024 * 1024):
            digest.update(chunk)
            out.write(chunk)
    return path, digest.hexdigest()
