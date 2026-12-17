"""Builds report/Freight_Rate_Report.docx and .pdf from outputs/ (run after run.py)."""
import json, subprocess
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent; OUT = ROOT / "outputs"; REP = ROOT / "report"; REP.mkdir(exist_ok=True)
m = json.loads((OUT / "metrics.json").read_text())
folds = pd.read_csv(OUT / "month_ahead_validation.csv")
noise = pd.read_csv(OUT / "quote_signal_noise_by_week.csv", index_col=0)
tr_n = noise["train_sd"].dropna(); va_n = noise["validation_sd"].dropna()
va_n.index = [w + 52 if w < 10 else w for w in va_n.index]  # Dec 29-31 fall in ISO week 1 of 2026
va_n = va_n.sort_index()

fig, ax = plt.subplots(figsize=(8, 3), dpi=160)
ax.plot(tr_n.index, tr_n, "o-", ms=3, color="#064A56", label="Jan-Oct (vs real price)")
ax.plot(va_n.index, va_n, "o-", ms=3, color="#C8553D", label="Nov-Dec (vs model price)")
ax.set_xlabel("ISO week of 2025"); ax.set_ylabel("spread of log(quote / price)")
ax.set_title("quote_signal matches price in some weeks and is noise in others", loc="left", fontsize=10)
ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8); fig.tight_layout()
fig.savefig(OUT / "quote_signal_noise.png"); plt.close(fig)

names = {"lane_median_baseline": "Lane median", "lgbm_with_market_and_quote": "LGBM + market, quote", "lgbm_final": "LGBM final"}
piv = folds.pivot(index="model", columns="month", values="MAPE_%").loc[list(names)]
rows = "\n".join(f"| {names[k]} | " + " | ".join(f"{v:.2f}" for v in piv.loc[k]) + f" | {m['month_ahead_mean'][k]['MAPE_%']:.2f} | {m['month_ahead_mean'][k]['MAE']:.0f} | {m['month_ahead_mean'][k]['MAE_all_rows']:.0f} |" for k in names)
imp = ", ".join(f"{k} {v}%" for k, v in list(m["feature_importance_gain_%"].items())[:6])
q = m["quote_signal_noise"]

md = f"""---
title: "Freight Rate Prediction: Approach and Validation"
author: "Joe P Joy"
---

## 1. Problem

Predict `posted_rate` for truck loads. Labelled data: {m['rows']:,} loads from {m['date_range'][0]} to {m['date_range'][1]}. Targets: 12,000 loads dated Nov-Dec 2025 (`validation.csv`) and a fixed lane for every day of December 2025. Because every target is in the future, the split has to be by time, never random.

## 2. Data quality found and fixed

| Issue | Count | Fix |
|---|---|---|
| Rate per mile under $0.80 or over $6 (impossible prices) | {m['label_outliers_dropped']} | Dropped from training only; still counted in the "all rows" MAE below |
| Negative weight | {m['negative_weights_made_positive']} | Sign flipped (same size as normal weights), flag column kept |
| Missing weight | {m['missing_weight_left_to_lightgbm']} | Left missing; LightGBM routes missing values natively |
| Missing market_index | {m['missing_market_index']} | Not needed: feature removed (below) |
| Nov-Dec lanes never seen in training | {m['validation_lanes_unseen_in_training_%']}% | City, coordinate and equipment features; lane encoding falls back to the equipment average |

**Key finding: `quote_signal` is a broken feed in some periods.** In weeks 1-13, 23-26 and 36-39 the quote equals the real rate per mile (median spread {q['train_good_weeks_median_sd']} in log terms). In the other weeks it is noise (spread {q['train_bad_weeks_median_sd']}) and carries no information about price. Nov-Dec shows a spread of {q['validation_median_sd']}, the same as the noisy August weeks, so the quote cannot be trusted for the loads we must predict. `market_index` also failed the month-ahead test (it helped some months and hurt others). Both were removed; the ablation below shows the effect.

![](../outputs/quote_signal_noise.png){{width=95%}}

## 3. Model

- **Target:** log(rate per mile). Removes the scale of distance, so a 300-mile and a 2,000-mile load count equally; the prediction is converted back to dollars.
- **Features:** log distance, equipment, weight, pickup and delivery city (categorical), city coordinates and their deltas, day of week, and an out-of-fold smoothed lane+equipment price encoding.
- **Model:** LightGBM, L1 loss (robust to the remaining noisy labels), 1,200 trees, 15 leaves, learning rate 0.03. Settings chosen by the month-ahead error below. Top features by gain: {imp}.

## 4. Split and validation

**Expanding-window, month-ahead validation:** for each month M in Jul-Oct, train on every earlier month and test on month M. This copies the real task (fit on the past, predict the next months) and shows stability across 4 different months. The final model is then refit on all clean Jan-Oct data.

| MAPE % by test month | Jul | Aug | Sep | Oct | Mean MAPE % | MAE $ | MAE $ all rows |
|---|---|---|---|---|---|---|---|
{rows}

"MAE all rows" includes the impossible-price labels, so it is the pessimistic number. The final model cuts error by about 44% against the lane-median baseline, and removing the two unstable signals improves error in every month except July.

## 5. December prediction chart

Fixed inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Only the date changes. The training data has no December, so the model makes no holiday claim: the curve shows its day-of-week pattern around ${m['december_chart_range'][0]:.0f}-{m['december_chart_range'][1]:.0f}, in line with this lane's history (21 Dry Van loads, median $808).

![](../scorer_results/candidate_december.png){{width=100%}}

## 6. Reproduce

`pip install -r requirements.txt`, place the provided files in `data/` and `score.py` in the repo root, then `python run.py`. It writes `validation_predictions.csv`, fills `data/december_chart_inputs.csv` and runs `score.py`.
"""
(REP / "report.md").write_text(md)
subprocess.run(["pandoc", "report.md", "-o", "Freight_Rate_Report.docx"], cwd=REP, check=True)
subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "Freight_Rate_Report.docx"], cwd=REP, check=True, capture_output=True)
print("ok", list(REP.iterdir()))
