# Freight Rate Prediction

Predicts `posted_rate` for truck loads with LightGBM. Trained on Jan-Oct 2025, predicts the 12,000 Nov-Dec loads in `validation.csv` and the fixed December lane chart.

**Month-ahead error (train on all earlier months, test on Jul, Aug, Sep, Oct):**

| Model | Mean MAPE | MAE |
|---|---|---|
| Lane median baseline | 4.37% | $104 |
| LightGBM + market_index + quote_signal | 3.64% | $82 |
| **LightGBM final** | **2.45%** | **$59** |

Full write-up: `report/Freight_Rate_Report.pdf`.

## Run

```bash
python -m pip install -r requirements.txt
# put the provided files in place (not committed: they belong to Spotter)
#   data/train_test.csv  data/validation.csv
#   data/validation_predictions_template.csv  data/december_chart_inputs.csv
#   score.py  (repo root)
python run.py           # ~1 min on CPU: validation, final model, both prediction files, runs score.py
python make_report.py   # optional: rebuilds the report (needs pandoc and LibreOffice)
```

Outputs: `validation_predictions.csv`, filled `data/december_chart_inputs.csv`, `scorer_results/candidate_december.png`, `outputs/metrics.json`, `outputs/month_ahead_validation.csv`.

## Approach in brief

- **Split:** by time only. Expanding-window, month-ahead folds (Jul-Oct), because every prediction target is in the future. Final model refit on all clean Jan-Oct rows.
- **Cleaning:** drop 536 labels with impossible rate per mile (< $0.80 or > $6), flip 292 negative weights, leave 300 missing weights to LightGBM.
- **Key finding:** `quote_signal` equals the real rate per mile in some weeks and is pure noise in others; Nov-Dec look like the noisy weeks. `market_index` is unstable month to month. Both are removed (ablation above).
- **Model:** target is log(rate per mile); features are distance, equipment, weight, cities, coordinates, day of week and an out-of-fold lane price encoding; L1 loss, 1,200 trees, 15 leaves.

## Files

| File | What it does |
|---|---|
| `freight_model.py` | Cleaning, features, lane encoder, model, metrics |
| `run.py` | Validation, final training, predictions, scorer |
| `make_report.py` | Report charts, DOCX and PDF |
