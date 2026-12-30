import io
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from api.job_store import JobStore
from api.main import app
from api.services import file_handler, job_runner, plan_guard

client = TestClient(app)


def upload(df, target="bought", name="shop.csv", **kwargs):
    return client.post("/upload", files={"file": (name, df.to_csv(index=False))}, data={"target_column": target}, **kwargs)


def finish(job_id):
    for _ in range(300):
        job = client.get(f"/jobs/{job_id}/status").json()
        if job["status"] in ("complete", "failed"):
            return job
        time.sleep(0.2)
    raise AssertionError("The job did not finish")


def test_upload_to_report_and_reuse(shop, monkeypatch):
    job_id = upload(shop).json()["job_id"]
    assert finish(job_id)["status"] == "complete"
    result = client.get(f"/jobs/{job_id}/result").json()
    assert result["target_column"] == "bought" and result["executive_summary"]
    assert client.get(f"/jobs/{job_id}/report/pdf").content.startswith(b"%PDF")
    assert "What drives bought" in client.get(f"/jobs/{job_id}/report/html").text
    assert not list(file_handler.Path(file_handler.UPLOADS_DIR).glob("*/data*"))  # the upload is deleted

    monkeypatch.setattr(job_runner.queue, "submit", lambda *a: pytest.fail("The same file was analysed twice"))
    again = upload(shop).json()["job_id"]
    assert again != job_id and client.get(f"/jobs/{again}/status").json()["status"] == "complete"


def test_errors_reach_the_user(shop):
    assert "not found" in finish(upload(shop, "nope").json()["job_id"])["error"]
    assert client.post("/upload", files={"file": ("a.exe", b"x")}).status_code == 400
    assert client.post("/upload", files={"file": ("a.csv", b"")}).json() == {"error": "Uploaded file is empty."}
    assert client.get("/jobs/unknown/status").status_code == 404


def test_file_name_cannot_leave_the_folder(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(file_handler, "UPLOADS_DIR", str(tmp_path / "in"))
    client.post("/columns", files={"file": ("../../evil.csv", b"a,b\n1,2\n")})
    assert not list(tmp_path.rglob("*evil*"))


def test_columns_of_every_file_type(shop):
    book = io.BytesIO()
    shop.to_excel(book, index=False)
    files = {"a.xlsx": book.getvalue(), "a.json": shop.to_json(orient="records").encode(), "a.csv": shop.to_csv(index=False, sep=";").encode()}
    for name, content in files.items():
        answer = client.post("/columns", files={"file": (name, content)}).json()
        assert (answer["columns"], answer["row_count"], len(answer["rows"])) == (list(shop.columns), 400, 5)
    assert client.post("/columns", files={"file": ("a.xlsx", b"not excel")}).status_code == 400


def test_production_plans(shop, monkeypatch):
    monkeypatch.setattr(plan_guard, "ENVIRONMENT", "production")
    monkeypatch.setattr(plan_guard, "JWT_SECRET", "s" * 40)
    job_id = upload(shop).json()["job_id"]
    finish(job_id)
    result = client.get(f"/jobs/{job_id}/result").json()
    assert result["explanations"]["locked"] and result["executive_summary"] is None
    assert client.get(f"/jobs/{job_id}/report/pdf").status_code == 403
    assert upload(shop).status_code == 403  # the free plan has one analysis

    def bearer(secret, **claims):
        return {"Authorization": "Bearer " + jwt.encode({"sub": "ana", "plan": "pro", "exp": time.time() + 60} | claims, secret, "HS256")}
    assert upload(shop, headers=bearer("s" * 40)).status_code == 200
    assert upload(shop, headers=bearer("x" * 40)).status_code == 403
    monkeypatch.setattr(plan_guard, "JWT_SECRET", "")
    assert upload(shop, headers=bearer("s" * 40)).status_code == 403


def test_jobs_survive_a_restart(tmp_path):
    path = str(tmp_path / "jobs.db")
    store = JobStore(path)
    done, running = store.create_job("a", "pro", "1"), store.create_job("a", "pro", "2")
    store.complete(done, {"x": 1})
    store.update_status(running, "modeling")
    store = JobStore(path)
    assert store.get_job(done)["result"] == {"x": 1}
    assert "restarted" in store.get_job(running)["error"]


def test_page_and_sample():
    assert "AI Business Analytics" in client.get("/").text
    assert client.get("/sample").text.startswith("customer_id,")
    assert all(client.get("/health").json()["pipeline_modules"].values())


def test_row_limit_message_has_the_numbers(shop, monkeypatch):
    monkeypatch.setitem(plan_guard.PLAN_LIMITS["pro"], "max_rows", 100)
    error = finish(upload(shop, "amount").json()["job_id"])["error"]
    assert "400 rows" in error and "allows 100" in error
