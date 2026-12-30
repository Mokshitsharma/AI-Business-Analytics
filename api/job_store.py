import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

PROGRESS_BY_STATUS = {
    "queued": 0, "cleaning": 10, "analyzing": 25, "modeling": 40, "explaining": 70,
    "generating_insights": 80, "generating_report": 88, "complete": 100,
}
MONTH = 30 * 24 * 3600


class JobStore:
    """Jobs in one SQLite file, so finished reports are still there after a restart."""

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock, self._db:
            self._db.execute(
                "create table if not exists jobs (job_id text primary key, owner text, plan text, digest text, status text, "
                "progress integer, error text, result text, created_at real, completed_at real)"
            )
            # Work that was running when the server stopped cannot finish
            self._db.execute(
                "update jobs set status = 'failed', error = 'The server was restarted. Please run the analysis again.', completed_at = ? "
                "where status not in ('complete', 'failed')", (time.time(),),
            )

    def _write(self, sql: str, *args) -> None:
        with self._lock, self._db:
            self._db.execute(sql, args)

    def _read(self, sql: str, *args) -> dict | None:
        with self._lock:
            row = self._db.execute(sql, args).fetchone()
        if row is None:
            return None
        job = dict(row)
        if job.get("result"):
            job["result"] = json.loads(job["result"])
        return job

    def create_job(self, owner: str, plan: str, digest: str) -> str:
        job_id = str(uuid.uuid4())
        self._write(
            "insert into jobs (job_id, owner, plan, digest, status, progress, created_at) values (?, ?, ?, ?, 'queued', 0, ?)",
            job_id, owner, plan, digest, time.time(),
        )
        return job_id

    def update_status(self, job_id: str, status: str) -> None:
        self._write("update jobs set status = ?, progress = ? where job_id = ?", status, PROGRESS_BY_STATUS[status], job_id)

    def complete(self, job_id: str, result: dict) -> None:
        self._write(
            "update jobs set status = 'complete', progress = 100, result = ?, completed_at = ? where job_id = ?",
            json.dumps(result), time.time(), job_id,
        )

    def fail(self, job_id: str, error: str) -> None:
        self._write("update jobs set status = 'failed', error = ?, completed_at = ? where job_id = ?", error, time.time(), job_id)

    def get_job(self, job_id: str) -> dict | None:
        return self._read("select * from jobs where job_id = ?", job_id)

    def find_result(self, digest: str) -> dict | None:
        """The result of an earlier analysis of the same file and target."""
        job = self._read("select * from jobs where digest = ? and status = 'complete' order by created_at desc limit 1", digest)
        return job and job["result"]

    def used_this_month(self, owner: str) -> int:
        row = self._read("select count(*) as n from jobs where owner = ? and status != 'failed' and created_at > ?", owner, time.time() - MONTH)
        return row["n"]
