<!-- readme-refresh 2026-11 -->
<div align="center">

# 📊 AI Business Analytics

**Upload a dataset, get an automated ML analysis and executive report**

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /> <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" /> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" /> <img src="https://img.shields.io/badge/SHAP-0B1628?style=for-the-badge" alt="SHAP" /> <img src="https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini" />

</div>

## Problem statement

Small businesses collect data in spreadsheets but rarely have a data scientist. Turning a CSV into a cleaned
dataset, a trained model, an explanation of what drives the outcome and a report for managers takes days of
specialist work.

## Solution

Upload a CSV or Excel file and pick the column to predict. The pipeline cleans the data, explores it, trains a
model, explains it with SHAP, finds trends and anomalies, and writes an executive summary with Gemini, all
packed into an HTML and PDF report. It runs from the command line or as a FastAPI web app with background jobs.

## ✨ Highlights

- Cleaning, EDA and feature engineering
- Automatic model training with SHAP explanations
- AI-written executive summary in an HTML and PDF report

<!-- body -->
Upload a business dataset (CSV/XLSX) and get an automated ML analysis: data
cleaning, EDA, model training, SHAP explainability, business insights, and an
AI-written executive summary — packaged into an HTML and PDF report.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```

Add your Gemini API key to `.env`:

```
GOOGLE_API_KEY=your-key-here
```

(If it's missing or the LLM call fails, the executive summary falls back to a
structured plain-text summary instead of crashing.)

## Usage

### CLI

```bash
python run.py --file path/to/data.csv --target target_column_name
```

Generates `data/outputs/report.html` and `data/outputs/report.pdf`.

### Web app (FastAPI + browser UI)

```bash
uvicorn api.main:app --reload
```

Then open http://127.0.0.1:8000 — upload a file, pick the target column, watch
the staged progress, and read / download the report. The same server exposes a
JSON API:

| Method | Path | Purpose |
|--------|------|---------|
| `GET`  | `/health` | pipeline module health |
| `POST` | `/upload` | multipart `file` + `target_column`; returns `job_id` |
| `GET`  | `/jobs/{id}/status` | status + progress (0–100) |
| `GET`  | `/jobs/{id}/result` | full report JSON once complete |
| `GET`  | `/jobs/{id}/report/html` · `/report/pdf` | rendered report files |

Analysis runs in a background thread; poll `/jobs/{id}/status` until
`complete`. In development every caller is treated as the `pro` plan; in
production the plan is read from a `plan` claim on a bearer JWT
(`api/services/plan_guard.py`).

### Legacy Streamlit app

```bash
streamlit run app/main.py
```

### Sample data

```bash
python scripts/generate_mock_data.py
```

Writes `data/samples/customer_churn.csv` (classification),
`monthly_sales.csv` (regression) and `tiny_classification.csv` (small-data edge
cases).

## Pipeline

`core/pipeline.py` orchestrates:

1. **Clean** (`core/preprocessing/cleaner.py`) — dedupe, type detection, missing-value imputation
2. **EDA** (`core/eda/analyzer.py`) — stats, correlations, distributions, data quality
3. **Feature engineering** (`core/features/engineer.py`) — scaling + one-hot encoding
4. **Train** (`core/models/trainer.py`) — auto classification/regression via RandomForest, with safe cross-validation for small datasets
5. **Explain** (`core/xai/shap_explainer.py`) — SHAP global/local feature importance
6. **Insights** (`core/insights/generator.py`) — trend, anomaly, and segment detection
7. **Report** (`reporting/report_builder.py`) — assembles everything plus an LLM-generated executive summary (`llm/`), rendered to HTML/PDF (`reporting/`)

## Tech stack

Python, pandas, NumPy, scikit-learn, SHAP, FastAPI, Uvicorn, Jinja2, ReportLab, Google Gemini, PyJWT,
Streamlit (legacy UI).

## Results

- One upload produces a full report (`report.html` and `report.pdf`) with model scores, SHAP feature
  importance and business insights.
- If the Gemini call fails, the summary falls back to structured text instead of failing the job.

## Limitations and future work

- Random Forest is the only model family; add gradient boosting and model comparison.
- Job state lives in process memory; a queue (Redis) is needed for several workers.


---

<div align="center"><sub>Built by <a href="https://github.com/Mokshitsharma">Mokshit Sharma</a> · <a href="https://mokshitsharma27.vercel.app/">Portfolio</a> · <a href="https://www.linkedin.com/in/mokshit-sharma-75b5ab305">LinkedIn</a></sub></div>

<!-- 8-layer -->
