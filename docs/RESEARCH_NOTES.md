# AI-Business-Analytics: research notes

Detailed results, scope and next steps. The overview is in the [README](../README.md).

## Sample data, 30 December 2026

| | Linear | Random forest | Gradient boosting |
|---|---|---|---|
| Sales, R² in cross-validation | 0.871 | 0.961 | **0.978** |
| Churn, ROC-AUC in cross-validation | **0.669** | 0.658 | 0.621 |

Churn on 240 unseen rows: ROC-AUC 0.719, accuracy 78.8%, the same accuracy as always answering "stays". The model ranks
customers but does not improve a yes/no answer, and the summary says so. Both files are generated, so these numbers show
that the pipeline finds the patterns that were put in; they say nothing about a real business.

## Limits and next steps

- SHAP shows what the model uses. It does not prove a cause.
- The queue runs inside one server process. Several servers would need a shared database and queue.
- The numbers above are from random test rows. Since then, tables with dates are tested on their latest rows.
