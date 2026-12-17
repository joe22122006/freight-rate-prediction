---
title: "Freight Rate Prediction: Approach and Validation"
author: "Joe P Joy"
---

## 1. Problem

Predict `posted_rate` for truck loads. Labelled data: 48,000 loads from 2025-01-01 to 2025-10-31. Targets: 12,000 loads dated Nov-Dec 2025 (`validation.csv`) and a fixed lane for every day of December 2025. Because every target is in the future, the split has to be by time, never random.

## 2. Data quality found and fixed

| Issue | Count | Fix |
|---|---|---|
| Rate per mile under $0.80 or over $6 (impossible prices) | 536 | Dropped from training only; still counted in the "all rows" MAE below |
| Negative weight | 292 | Sign flipped (same size as normal weights), flag column kept |
| Missing weight | 300 | Left missing; LightGBM routes missing values natively |
| Missing market_index | 374 | Not needed: feature removed (below) |
| Nov-Dec lanes never seen in training | 12.2% | City, coordinate and equipment features; lane encoding falls back to the equipment average |

**Key finding: `quote_signal` is a broken feed in some periods.** In weeks 1-13, 23-26 and 36-39 the quote equals the real rate per mile (median spread 0.039 in log terms). In the other weeks it is noise (spread 0.251) and carries no information about price. Nov-Dec shows a spread of 0.158, the same as the noisy August weeks, so the quote cannot be trusted for the loads we must predict. `market_index` also failed the month-ahead test (it helped some months and hurt others). Both were removed; the ablation below shows the effect.

![](../outputs/quote_signal_noise.png){width=95%}

## 3. Model

- **Target:** log(rate per mile). Removes the scale of distance, so a 300-mile and a 2,000-mile load count equally; the prediction is converted back to dollars.
- **Features:** log distance, equipment, weight, pickup and delivery city (categorical), city coordinates and their deltas, day of week, and an out-of-fold smoothed lane+equipment price encoding.
- **Model:** LightGBM, L1 loss (robust to the remaining noisy labels), 1,200 trees, 15 leaves, learning rate 0.03. Settings chosen by the month-ahead error below. Top features by gain: lane_te 36.9%, log_distance 27.5%, weight 9.4%, delivery 9.3%, pickup 9.0%, equipment 4.3%.

## 4. Split and validation

**Expanding-window, month-ahead validation:** for each month M in Jul-Oct, train on every earlier month and test on month M. This copies the real task (fit on the past, predict the next months) and shows stability across 4 different months. The final model is then refit on all clean Jan-Oct data.

| MAPE % by test month | Jul | Aug | Sep | Oct | Mean MAPE % | MAE $ | MAE $ all rows |
|---|---|---|---|---|---|---|---|
| Lane median | 4.86 | 4.34 | 4.27 | 4.00 | 4.37 | 104 | 148 |
| LGBM + market, quote | 2.20 | 5.82 | 3.41 | 3.15 | 3.64 | 82 | 126 |
| LGBM final | 3.03 | 2.30 | 2.39 | 2.09 | 2.45 | 59 | 103 |

"MAE all rows" includes the impossible-price labels, so it is the pessimistic number. The final model cuts error by about 44% against the lane-median baseline, and removing the two unstable signals improves error in every month except July.

## 5. December prediction chart

Fixed inputs: Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb. Only the date changes. The training data has no December, so the model makes no holiday claim: the curve shows its day-of-week pattern around $809-828, in line with this lane's history (21 Dry Van loads, median $808).

![](../scorer_results/candidate_december.png){width=100%}

## 6. Reproduce

`pip install -r requirements.txt`, place the provided files in `data/` and `score.py` in the repo root, then `python run.py`. It writes `validation_predictions.csv`, fills `data/december_chart_inputs.csv` and runs `score.py`.
