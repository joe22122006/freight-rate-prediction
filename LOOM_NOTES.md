# Loom talking points (2-3 min, camera on)

1. **Data (30s):** 48k loads Jan-Oct 2025; predict Nov-Dec, so I split by time. Rate scales with distance, so I model rate per mile.
2. **Data quality (45s):** 536 impossible prices dropped from training; 292 negative weights flipped; 300 missing weights. Show the quote_signal chart: it equals price in some weeks and is noise in others, and Nov-Dec look like the noisy weeks, so I removed it. market_index also failed the month-ahead test.
3. **Model (30s):** LightGBM on log rate per mile with L1 loss; lane price encoding plus cities and coordinates handle the 12% unseen lanes.
4. **Validation (30s):** month-ahead folds Jul-Oct. 2.45% MAPE vs 4.37% for the lane median; adding market and quote makes it worse (3.64%).
5. **Code (30s):** freight_model.py (LaneEncoder out-of-fold, FEATURES list), run.py (month_ahead, final fit, score.py). December chart: weekday pattern around $809-828, matching this lane's history.
