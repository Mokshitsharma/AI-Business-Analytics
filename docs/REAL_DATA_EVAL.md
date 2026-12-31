# Test on real shop sales: UCI Online Retail II

**Weekly sales forecast: PASS.** The error (MAE) is 24.3% lower than "same as last week"; the fixed target was 15%.
The 95% interval of that improvement is 8.8% to 35.7%, so 12 weeks do not prove that the true gain is above 15%.
Against a 4-week average the gain is 8.4%, and its interval (-35.0% to 35.7%) includes zero.

**App reports: every checked figure is calculated correctly, but the app could not take the raw file**, and its headline
R² does not hold for future orders. See "Report check".

Since this test, the method is in the app (`core/forecast/weekly.py`), and tables with dates are tested on their latest rows.
See "Added after the final run". The 12-week result was not repeated on new data and is unchanged.

## Run it again

```bash
pip install -r requirements-dev.txt pypdf
python scripts/download_online_retail.py          # data/raw/, never committed
python scripts/eval_real_data.py final            # repeats the 12 weeks and compares them with the recorded result
pytest
```

Report check, for parts 1, 2, 3 and the targets Quantity and Price (`OMP_NUM_THREADS=1` keeps parallel runs fast):

```bash
python scripts/audit_app_report.py raw Quantity   # the downloaded workbook
python scripts/audit_app_report.py 1 Quantity     # upload -> report
python scripts/check_app_report.py 1 Quantity     # compare every figure
python scripts/split_check.py                     # headline R² and the choice of test rows
```

`eval_real_data.py tune` refuses to run once the final weeks have been used.

## Data

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii): 1,067,371 rows, 2009-12-01 to
2011-12-09, in two sheets. SHA-256 of the workbook: `bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980`.

Weekly sales are net product sales in pounds, Monday to Sunday. Only full weeks count: 104, from 2009-12-07 to the week
of 2011-11-28. The rules were written before the sales were seen, and run in this order:

| Rule | Rows | Value (£) | Why |
|---|---:|---:|---|
| Required cell empty: removed | 0 | 0 | |
| Exact repeat of an earlier row: removed | 34,335 | 431,716.87 | 1 to 9 December 2010 is in both sheets (22,523 rows in each). Some repeats inside an invoice may be real; the file cannot show which |
| Price zero or negative: removed | 6,019 | -158,676.14 | stock corrections, write-offs and bad debt, not sales |
| Not a product: removed | 5,765 | 86,788.94 | postage, bank and Amazon fees, discounts, manual entries, samples, vouchers, tests: codes that do not start with five digits or `DCGS` |
| Negative quantity without a cancellation invoice: removed | 0 | 0 | all of them had a price of zero or below |
| Cancellation with a positive quantity: removed | 0 | 0 | |
| Cancellation (invoice starts with C): kept as negative sales | 17,914 | -716,425.97 | counted in the week it was issued. Removing the original sale would use information from later |
| Customer ID missing: kept | 227,089 | 2,568,806.36 | the sale is real, and the ID is not used |

No outlier and no week was dropped. The week of 2010-12-27 has zero sales because the shop was closed. A week without
sales at any other time stops the script instead of being filled in.

## Method

- Forecast one week ahead, rolling. For each week the method gets a copy of the earlier weeks only.
- Tuning: 40 weeks, 2010-12-06 to 2011-09-05. The last 12 full weeks were cut off before tuning.
- 44 candidates: averages, smoothing, last-year seasonality, and the app's three regression models trained again each week.
- Chosen on tuning MAE: `average of the last 4 weeks x (last year's move) ^ 0.5`. Last year's move is the same week a year
  ago divided by the 4 weeks before it.
- Order in git: method and rules, then the tuning result, then the final weeks, each committed before the next step.
- Leakage tests (`tests/test_real_data_eval.py`): replacing the forecast week and all later weeks must not change any of
  the methods' forecasts; later rows must not change earlier weekly totals; no random split is used.

| Method | Tuning MAE (40 weeks) | Final MAE (12 weeks) |
|---|---:|---:|
| **Chosen: seasonal, 4 weeks, strength 0.5** | **27,084** | **46,993** |
| Same as last week | 37,863 | 62,100 |
| 4-week average | 38,023 | 51,301 |
| App model: random forest | 36,934 | not run |
| App model: gradient boosting | 39,938 | not run |
| App model: linear regression | 60,990 | not run |

Tuning improvement was 28.5%. It is the best of 44 tries, so it is optimistic; 24.3% is the honest number.

## Final 12 weeks, run once

| Week of | Actual £ | Forecast £ | 95% interval | Error | Last week's error | 4-week average's error |
|---|---:|---:|---|---:|---:|---:|
| 2011-09-12 | 222,270 | 172,432 | 83,775 to 261,088 | 49,838 | 36,976 | 59,707 |
| 2011-09-19 | 319,746 | 226,527 | 137,870 to 315,184 (missed) | 93,219 | 97,476 | 144,089 |
| 2011-09-26 | 202,359 | 284,660 | 196,003 to 373,316 | -82,301 | -117,387 | -13,774 |
| 2011-10-03 | 300,307 | 260,204 | 171,548 to 348,861 | 40,103 | 97,949 | 67,890 |
| 2011-10-10 | 204,251 | 297,928 | 209,272 to 386,585 (missed) | -93,677 | -96,056 | -56,919 |
| 2011-10-17 | 259,054 | 237,847 | 149,190 to 326,503 | 21,207 | 54,802 | 2,388 |
| 2011-10-24 | 234,203 | 209,081 | 120,425 to 297,738 | 25,122 | -24,851 | -7,290 |
| 2011-10-31 | 288,344 | 262,098 | 173,441 to 350,754 | 26,247 | 54,142 | 38,891 |
| 2011-11-07 | 350,123 | 293,428 | 204,772 to 382,085 | 56,695 | 61,779 | 103,660 |
| 2011-11-14 | 369,129 | 320,500 | 231,844 to 409,157 | 48,629 | 19,006 | 86,198 |
| 2011-11-21 | 295,233 | 305,981 | 217,324 to 394,638 | -10,748 | -73,896 | -15,217 |
| 2011-11-28 | 306,115 | 322,250 | 233,593 to 410,907 | -16,135 | 10,882 | -19,593 |

Errors are actual minus forecast. **MAE: 46,993, against 62,100 for last week and 51,301 for the 4-week average.**

| 95% interval (block bootstrap, 3-week blocks, 10,000 draws) | Low | High |
|---|---:|---:|
| MAE, chosen method | 31,014 | 65,201 |
| MAE, same as last week | 42,679 | 86,852 |
| Improvement over last week | 8.8% | 35.7% |
| Improvement over the 4-week average | -35.0% | 35.7% |

The chosen method was closer than last week in 8 of 12 weeks. The forecast interval (±£88,657, from the 40 tuning weeks)
contained 10 of 12 weeks, 83% instead of 95%: it was made on quieter months and is too narrow for the autumn.

## Worst failures

1. **Week of 2011-10-10: £93,677 too high.** Sales fell by £96,056 after a strong week, while last year they rose at this
   time. It includes £17,017 of cancellations.
2. **Week of 2011-09-19: £93,219 too low.** Two orders of customer 17450 brought £53,803. Weekly totals cannot show that
   a big order is coming.
3. **Week of 2011-09-26: £82,301 too high.** Last year this week was 73% above its 4 weeks before; this year it was 6% below.

The method was too low in 8 of 12 weeks: it halves last year's autumn growth.

## Report check

### The raw workbook (before any fix)

| Step | Result |
|---|---|
| `/columns` | shows 525,461 rows. **Wrong: the file has 1,067,371.** Only the first sheet was read, without a message |
| `/upload` | **fails: "Row limit exceeded"**. The largest plan allows 500,000 rows, so there is no report |

To test the reports anyway, all raw rows were uploaded unchanged as three consecutive CSV files (355,791 + 355,791 +
355,789), with Quantity and then Price as the target. The file has no sales column, so the app cannot report sales.

### Every figure

`check_app_report.py` reads the HTML and PDF files and recomputes each figure from the raw workbook without the app's code:
row counts, repeats, empty cells, unusual values, model scores (trained again), driver bars, and the summary.

| Part, target | Figures before the fixes | Wrong | Figures after | Wrong |
|---|---:|---:|---:|---:|
| 1, Quantity | 40 | 0 | 41 | 0 |
| 1, Price | 39 | 0 | 40 | 0 |
| 2, Quantity | 39 | 0 | 40 | 0 |
| 2, Price | 39 | 0 | 40 | 0 |
| 3, Quantity | 40 | 0 | 41 | 0 |
| 3, Price | 40 | 0 | 41 | 0 |
| **All** | **237** | **0** | **243** | **0** |

Each figure is in `evaluation/results/report_check.csv`. "Before" is the app at commit `8ebf285`. As a test of the checker,
two figures in a saved report were changed by hand; both were reported as wrong. The only wrong figure found in the app is
the row count of the workbook, above.

In this first check the scores repeat the app's random split, used until then, so "right" means calculated as described, not useful:

- **The headline R² is not stable and does not hold for later orders.** Part 1 says "explains 37%". Other random choices of
  test rows give 0.283 to 0.524, and training on the first 80% of the time and testing on the last 20% gives **-0.064**,
  worse than guessing the average. The app's cross-validation score, 0.088, was the warning.
- **"Typical error (RMSE)" is not typical here.** Part 1, Quantity shows 102.9, but half of the errors are below 3.9: a few
  huge orders and cancellations make up the rest.
- **Customer ID is used as a number** and listed as a main driver. A higher ID has no meaning.
- **Cancellations and stock corrections are not recognised**; they go into the averages as normal rows.
- **Slow on big files.** When the random forest wins, SHAP takes minutes: part 2, Quantity took 543 s.

### Fixed on this branch

The forecast result above does not depend on these changes.

| Problem | Before | After |
|---|---|---|
| Rows read from the workbook | 525,461 | 1,067,371 (sheets with the same columns are joined) |
| Message for a file that is too big | "Row limit exceeded" | the file's rows, the plan's limit, and what to do |
| Part 2, Quantity, upload to report | 543 s | 112 s (above 20,000 training rows, each tree of the forest sees 20,000 of them) |
| Usual size of an error | RMSE only | also "Half of the errors are smaller than" |

The forest change costs or gains accuracy depending on the part: for Quantity, R² went from
-0.563 to -0.055 in part 2 and from 0.081 to 0.095 in part 3, but the mean absolute error got worse, from 8.6 to 9.7 and
from 6.9 to 7.9. Times were measured while other jobs used the same 4 cores.
The raw workbook is still refused, because it is over the plan limit of 500,000 rows.

### Added after the final run

**1. Test on later rows.** If the table has a date column, the latest 20% of the rows are the test, and cross-validation also goes
forward in time. Random rows are used only without dates, or when the dates give no fair test; the report says which it was.
The three parts again (R² on the test rows):

| Part, target | Random rows, before | Latest rows, now |
|---|---:|---:|
| 1, Quantity | 0.366 | -0.017 |
| 2, Quantity | -0.055 | 0.003 |
| 3, Quantity | 0.095 | 0.000 |
| 1, Price | 0.010 | -0.110 |
| 2, Price | 0.002 | -0.001 |
| 3, Price | 0.090 | -0.002 |

So the app now says that these columns do not predict later order lines of this shop. That is the honest answer.

**2. Weekly sales forecast.** The report, the web page and the PDF show next week's sales, a range, and how the method did on up to
40 earlier weeks of the same file. The app finds a date column and a sales column, or quantity and price, by name; cancellations with a
negative quantity are subtracted in their week, half weeks are left out, and at least 16 full weeks are needed.

- It is the tested method, not a copy: `evaluation/forecast.py` imports it from the app, and `eval_real_data.py final` gives the recorded result.
- The app cannot know which stock codes are postage or fees, so its weekly sales include them (week of 2011-11-28: £318,903, against £306,115 above).
- On the whole workbook the average error over the last 40 weeks is 32,234, 20% less than "same as last week". These weeks were
  used for tuning and for the final test, so this checks the app and is not a new result.
- The range covers 80% of the tested weeks, not 95%.
- In part 2, which has less than a year of history, the method is **not** better than last week (48,082 against 42,062), and the report says "Do not rely on it".

**All figures checked again:** 48 in each of the six reports, 288 in total, 0 wrong (`evaluation/results/report_check_latest_rows.csv`).

## Top fixes still to do

1. **Take files over 500,000 rows**, for example by adding them up per week first, and treat ID columns such as Customer ID as
   labels, not numbers.
