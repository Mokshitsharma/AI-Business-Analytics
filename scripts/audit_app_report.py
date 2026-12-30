"""
Sends the raw workbook through the app's API and saves the reports for scripts/check_app_report.py.

  python scripts/audit_app_report.py 1 Quantity     part 1, 2 or 3 of the raw rows, and the target column
  python scripts/audit_app_report.py raw Quantity   the workbook as it was downloaded

The workbook has more rows than the largest plan allows, so all raw rows are also sent as three consecutive CSV files,
unchanged and in file order. Everything is written to data/raw/audit (git-ignored).
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
FOLDER = Path(os.getenv("AUDIT_DIR", ROOT / "data/raw/audit"))
PARTS = 3


def part(raw, number: int):
    size = -(-len(raw) // PARTS)
    return raw.iloc[(number - 1) * size:number * size].drop(columns="sheet")


def main(which: str, target: str) -> None:
    out = FOLDER / f"{which}-{target}"
    out.mkdir(parents=True, exist_ok=True)
    os.environ.update(ENVIRONMENT="development", GOOGLE_API_KEY="", JOBS_DB=str(out / "jobs.db"), UPLOADS_DIR=str(out / "uploads"), OUTPUTS_DIR=str(out / "reports"))
    sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from api.main import app
    from evaluation.online_retail import RAW, load_raw

    name, content = (RAW.name, RAW.read_bytes()) if which == "raw" else (f"part{which}.csv", part(load_raw(), int(which)).to_csv(index=False).encode())
    client, started = TestClient(app), time.time()
    columns = client.post("/columns", files={"file": (name, content)}).json()
    job = client.post("/upload", files={"file": (name, content)}, data={"target_column": target}).json()
    while (status := client.get(job["poll_url"]).json())["status"] not in ("complete", "failed"):
        time.sleep(1)
    (out / "status.json").write_text(json.dumps({"rows_seen_by_columns": columns["row_count"], "status": status["status"], "error": status["error"]}, indent=2))
    print(f"{which} {target}: {status['status']} {status['error'] or ''} rows seen {columns['row_count']}, {time.time() - started:.0f}s")
    if status["status"] == "complete":
        (out / "result.json").write_text(json.dumps(client.get(f"/jobs/{job['job_id']}/result").json(), indent=2))
        for kind in ("html", "pdf"):
            (out / f"report.{kind}").write_bytes(client.get(f"/jobs/{job['job_id']}/report/{kind}").content)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
