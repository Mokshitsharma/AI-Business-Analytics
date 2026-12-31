<!-- readme-refresh 2026-11 -->
<div align="center">

# 📊 AI Business Analytics

**Upload a dataset, get an automated ML analysis and executive report**

<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /> <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" /> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" /> <img src="https://img.shields.io/badge/SHAP-0B1628?style=for-the-badge" alt="SHAP" /> <img src="https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white" alt="Gemini" />

</div>

<!-- headline -->
- One upload compares **3 models**, tests the best on unseen rows and explains it with SHAP, in an HTML + PDF report
- On the sample sales data: **R² 0.98**, typical error 579 against 4,352 for guessing the average, tested on the latest 20% of orders
- Tables with dates also get a **sales forecast for the next week**, with its error on earlier weeks
- **102** automated tests

[**Research notes**](docs/RESEARCH_NOTES.md)
<!-- /headline -->

## Tested on real data

1,067,371 rows of real shop sales ([UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii)). Over 12 unseen weeks, the weekly forecast's error was
**24.3% lower than repeating last week's sales** (95% interval 8.8 to 35.7%). Against a 4-week average, the 8.4% gain is not conclusive.

[Full report](docs/REAL_DATA_EVAL.md)

## Problem statement

Small businesses collect data in spreadsheets but rarely have a data scientist. Turning a CSV into a cleaned
dataset, a trained model, an explanation of what drives the outcome and a report for managers takes days of
specialist work.

## Solution

Upload a CSV, Excel or JSON file and pick the column to predict. The app cleans the data, compares three models,
explains the best one with SHAP, finds trends, group differences and unusual values, and writes an executive summary
with Gemini. Everything is packed into an HTML and a PDF report. It runs as a FastAPI web app or from the command line.

## ✨ Highlights

- **Fair scores**: models are chosen by cross-validation on the training rows, tested on rows they never saw, and always
  shown next to simple guessing. If the table has dates, the test rows are the latest ones. Rows without a target value are left out, never guessed.
- **Drivers people understand**: SHAP effects are added up per uploaded column, not per encoded feature.
- **Findings, not noise**: a trend or a group difference is listed only when it is unlikely to be chance (p < 0.01).
- **Next week's sales**: from a date and a sales column (or quantity and price), with a range and an honest comparison with
  "same as last week". It says so when the forecast does not help.
- **Works without an AI key**: the summary is then written from the measured findings.
- **Built for real use**: jobs are kept in SQLite and survive a restart, a queue limits the load, the same file is not
  analysed twice, uploads are deleted after the analysis, and plans come from signed tokens.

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

The key is optional. Without it, the summary is written from the measured findings.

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

Then open http://127.0.0.1:8000. Upload a file (or use the sample data), pick the target column, watch the progress, and
read or download the report. The same server has a JSON API, with docs at `/docs`:

| Method | Path | Purpose |
|--------|------|---------|
| `POST` | `/columns` | columns and first rows of a file |
| `POST` | `/upload` | multipart `file` + `target_column`; returns `job_id` |
| `GET`  | `/jobs/{id}/status` | status + progress (0–100) |
| `GET`  | `/jobs/{id}/result` | full report JSON once complete |
| `GET`  | `/jobs/{id}/report/html` · `/report/pdf` | rendered report files |
| `GET`  | `/health` | pipeline module health |

In development every caller has the `pro` plan. With `ENVIRONMENT=production`, the plan comes from the `plan` and `sub`
claims of a signed token (`JWT_SECRET`), and callers without one get the `free` limits (`api/services/plan_guard.py`).

A small Streamlit version is in `app/main.py` (`streamlit run app/main.py`).

### Tests

```bash
pip install -r requirements-dev.txt
pytest
```

### Sample data

```bash
python scripts/generate_mock_data.py
```

Writes `data/samples/customer_churn.csv` (classification),
`monthly_sales.csv` (regression) and `tiny_classification.csv` (small-data edge
cases).

## Architecture

```
core/preprocessing   repeated rows, dates, data quality of the uploaded file
core/features        drops IDs and free text; imputing, scaling and encoding inside the model pipeline
core/models          linear model vs random forest vs gradient boosting -> best by cross-validation -> test on unseen rows (the latest ones if there are dates)
core/forecast        next week's sales, tested on the weeks before
core/xai             SHAP effect of each column
core/insights        trends over time, group differences, unusual values
llm                  Gemini summary, or a summary from the findings
reporting            HTML and PDF
api                  FastAPI, SQLite job store, queue, plans, web page
```

**Tech stack:** Python, pandas, scikit-learn, SciPy, SHAP, FastAPI, SQLite, Jinja2, ReportLab, Google Gemini, PyJWT,
Streamlit, pytest.

## Results on the sample data

| Dataset | Target | Best model | Result on unseen rows | Simple guessing |
|---|---|---|---|---|
| 900 sales orders | revenue | Gradient boosting | **R² 0.98**, typical error **579** | typical error 4,352 |
| 1,200 customers | churned | Logistic regression | **ROC-AUC 0.72** | 0.50 |

The sample files are generated (`scripts/generate_mock_data.py`).

---

<div align="center"><sub>Built by <a href="https://github.com/Mokshitsharma">Mokshit Sharma</a> · <a href="https://mokshitsharma27.vercel.app/">Portfolio</a> · <a href="https://www.linkedin.com/in/mokshit-sharma-75b5ab305">LinkedIn</a></sub></div>

<!-- 8-layer -->
