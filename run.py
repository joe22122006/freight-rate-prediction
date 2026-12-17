"""End-to-end: validate, train the final model, write both prediction files, run Spotter's scorer.

    python run.py        # about a minute on a laptop CPU
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import freight_model as fm

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "data", ROOT / "outputs"
MONTHS = ["2025-07", "2025-08", "2025-09", "2025-10"]   # month-ahead folds


def lane_median(train, test):
    rpm = train["posted_rate"] / train["distance"]
    key = lambda d: d["pickup"].astype(str) + "|" + d["delivery"].astype(str) + "|" + d["equipment"].astype(str)
    eq = rpm.groupby(train["equipment"].astype(str)).median()
    lane_rpm = key(test).map(rpm.groupby(key(train)).median()).fillna(test["equipment"].astype(str).map(eq))
    return (lane_rpm * test["distance"]).to_numpy()


def month_ahead(clean, raw):
    """Expanding window: train on every month before M, test on month M. Mirrors the real task
    (fit on the past, predict Nov-Dec). Reports error on clean labels and MAE on all labels."""
    rows = []
    for month in MONTHS:
        start = pd.Timestamp(month + "-01"); end = start + pd.offsets.MonthBegin(1)
        tr = clean[clean["date"] < start]
        te_all = raw[(raw["date"] >= start) & (raw["date"] < end)]
        te = clean[(clean["date"] >= start) & (clean["date"] < end)]
        preds = {"lane_median_baseline": lambda d: lane_median(tr, d),
                 "lgbm_with_market_and_quote": fm.FreightModel(fm.WITH_SIGNALS).fit(tr).predict,
                 "lgbm_final": fm.FreightModel(fm.FEATURES).fit(tr).predict}
        for name, f in preds.items():
            rows.append({"month": month, "model": name,
                         **{k: round(v, 2) for k, v in fm.metrics(te["posted_rate"], f(te)).items()},
                         "MAE_all_rows": round(fm.metrics(te_all["posted_rate"], f(te_all))["MAE"], 2)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True)
    raw0 = fm.load(DATA / "train_test.csv")
    raw = fm.fix_inputs(raw0)
    coords = fm.city_coords(raw)
    raw = fm.add_features(raw, coords)
    val = fm.add_features(fm.fix_inputs(fm.load(DATA / "validation.csv")), coords)
    clean, clean_log = fm.clean_train(raw)
    report = {"rows": len(raw0), "date_range": [str(raw0["date"].min().date()), str(raw0["date"].max().date())],
              "label_outliers_dropped": clean_log["rate_outliers_dropped"],
              "negative_weights_made_positive": int(raw["weight_was_negative"].sum()),
              "missing_weight_left_to_lightgbm": int(raw0["weight"].isna().sum()),
              "missing_market_index": int(raw0["market_index"].isna().sum()),
              "validation_lanes_unseen_in_training_%": round(float((~val["lane"].astype(str).isin(set(raw["lane"].astype(str)))).mean() * 100), 1)}

    # 1) Month-ahead validation and the ablation that removed market_index / quote_signal.
    folds = month_ahead(clean, raw)
    folds.to_csv(OUT / "month_ahead_validation.csv", index=False)
    summary = folds.groupby("model")[["MAPE_%", "MAE", "median_APE_%", "MAE_all_rows"]].mean().round(2)
    report["month_ahead_mean"] = summary.to_dict(orient="index")

    # 2) Why quote_signal was dropped: how well it matches the real price, week by week.
    final = fm.FreightModel(fm.FEATURES).fit(clean)
    train_noise = fm.quote_noise_by_week(clean, clean["posted_rate"] / clean["distance"])
    val_noise = fm.quote_noise_by_week(val, final.predict(val) / val["distance"])
    pd.DataFrame({"train_sd": train_noise, "validation_sd": val_noise}).round(3).to_csv(OUT / "quote_signal_noise_by_week.csv")
    report["quote_signal_noise"] = {"train_good_weeks_median_sd": round(float(train_noise[train_noise < 0.05].median()), 3),
                                    "train_bad_weeks_median_sd": round(float(train_noise[train_noise >= 0.05].median()), 3),
                                    "validation_median_sd": round(float(val_noise.median()), 3)}

    # 3) Final model on all clean Jan-Oct data -> both prediction files.
    tmpl = pd.read_csv(DATA / "validation_predictions_template.csv")
    tmpl["predicted_rate"] = tmpl["load_id"].map(pd.Series(final.predict(val), index=val["load_id"])).round(2)
    tmpl.to_csv(ROOT / "validation_predictions.csv", index=False)

    dec = pd.read_csv(DATA / "december_chart_inputs.csv")
    dx = fm.add_features(fm.fix_inputs(dec.assign(date=pd.to_datetime(dec["date"]))), coords)
    dec["predicted_rate"] = np.round(final.predict(dx), 2)
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)

    imp = pd.Series(final.model.booster_.feature_importance("gain"), index=fm.FEATURES)
    report["feature_importance_gain_%"] = (imp / imp.sum() * 100).round(1).sort_values(ascending=False).to_dict()
    report["validation_predictions"] = tmpl["predicted_rate"].describe().round(2).to_dict()
    report["december_chart_range"] = [float(dec["predicted_rate"].min()), float(dec["predicted_rate"].max())]
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, default=float))
    print(summary.to_string()); print(json.dumps(report["quote_signal_noise"]))

    subprocess.run([sys.executable, str(ROOT / "score.py"), "--predictions", str(ROOT / "validation_predictions.csv"),
                    "--december-predictions", str(DATA / "december_chart_inputs.csv"),
                    "--output-dir", str(ROOT / "scorer_results")], check=True)


if __name__ == "__main__":
    main()
