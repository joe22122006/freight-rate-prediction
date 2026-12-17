"""Freight rate model: cleaning, features and a LightGBM regressor on log rate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

CATS = ["pickup", "delivery", "equipment"]
RPM_MIN, RPM_MAX = 0.8, 6.0  # rate-per-mile outside this range is treated as a data error


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def clean_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Drop impossible labels. Returns cleaned frame and a log of what was removed."""
    rpm = df["posted_rate"] / df["distance"]
    bad = (rpm < RPM_MIN) | (rpm > RPM_MAX)
    return df.loc[~bad].copy(), {"rows_in": len(df), "rate_outliers_dropped": int(bad.sum())}


def fix_inputs(df: pd.DataFrame) -> pd.DataFrame:
    """Input fixes applied identically to every split."""
    df = df.copy()
    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight"] = df["weight"].abs()  # negative weights look like sign-flipped values
    return df


def quote_noise_by_week(df: pd.DataFrame, rpm_estimate) -> pd.Series:
    """Spread of log(quote_signal / rate-per-mile) per ISO week. ~0.02 means the quote feed matches the
    price; ~0.16-0.27 means the feed is noise. rpm_estimate can be the label (training) or a model
    prediction (validation, where labels are unknown)."""
    dev = np.log(df["quote_signal"] / np.asarray(rpm_estimate))
    return dev.groupby(df["date"].dt.isocalendar().week).std()


def city_coords(train: pd.DataFrame) -> dict:
    p = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    d = train.groupby("delivery")[["delivery_lat", "delivery_lon"]].first()
    return {"p": p, "d": d}


def add_features(df: pd.DataFrame, coords: dict) -> pd.DataFrame:
    df = df.copy()
    if "pickup_lat" not in df:  # December chart rows carry only city names
        df = df.join(coords["p"], on="pickup").join(coords["d"], on="delivery")
    df["log_distance"] = np.log(df["distance"])
    df["dow"] = df["date"].dt.dayofweek
    df["lat_delta"] = df["delivery_lat"] - df["pickup_lat"]
    df["lon_delta"] = df["delivery_lon"] - df["pickup_lon"]
    df["lane"] = df["pickup"] + "|" + df["delivery"]
    for c in CATS:
        df[c] = df[c].astype("category")
    return df


class LaneEncoder:
    """Smoothed mean of log rate-per-mile per lane+equipment. Out-of-fold on training rows so the
    model never sees its own label; unseen lanes fall back to the equipment average."""

    def __init__(self, m: float = 10.0, folds: int = 5, seed: int = 0):
        self.m, self.folds, self.seed = m, folds, seed

    @staticmethod
    def _key(df):
        return df["lane"].astype(str) + "|" + df["equipment"].astype(str)

    def _table(self, df, y):
        g = pd.DataFrame({"k": self._key(df), "e": df["equipment"].astype(str), "y": y})
        prior = g.groupby("e")["y"].mean()
        s = g.groupby("k").agg(n=("y", "size"), mu=("y", "mean"), e=("e", "first"))
        s["te"] = (s["n"] * s["mu"] + self.m * s["e"].map(prior)) / (s["n"] + self.m)
        return s["te"], s["n"], prior

    def fit_transform(self, df, y):
        out = np.zeros(len(df))
        idx = np.random.default_rng(self.seed).integers(0, self.folds, len(df))
        for k in range(self.folds):
            tr, te_ = idx != k, idx == k
            tab, _, prior = self._table(df[tr], y[tr])
            out[te_] = self._apply(df[te_], tab, prior)
        self.tab, self.n, self.prior = self._table(df, y)
        return out

    def _apply(self, df, tab, prior):
        v = self._key(df).map(tab)
        return v.fillna(df["equipment"].astype(str).map(prior)).to_numpy(float)

    def transform(self, df):
        return self._apply(df, self.tab, self.prior)


FEATURES = ["log_distance", "equipment", "weight", "weight_was_negative", "pickup", "delivery",
            "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "lat_delta", "lon_delta",
            "dow", "lane_te"]
# Tried and rejected (month-ahead error got worse, see README): load market_index, daily market
# index, quote_signal. They only use columns that exist in validation.csv, so they are easy to re-add.
WITH_SIGNALS = FEATURES + ["market_index", "quote_signal"]

# Tree count and size picked by month-ahead error on Jul-Oct (see README).
PARAMS = dict(objective="regression_l1", learning_rate=0.03, num_leaves=15, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
              n_estimators=1200, verbose=-1, random_state=0)


def target(df):
    """log rate-per-mile: removes the scale of distance so errors are comparable across lanes."""
    return np.log(df["posted_rate"] / df["distance"]).to_numpy()


def to_rate(pred_log_rpm, df):
    return np.exp(pred_log_rpm) * df["distance"].to_numpy()


class FreightModel:
    def __init__(self, features, params=None, n_estimators=None):
        self.features = features
        self.params = dict(PARAMS, **(params or {}))
        if n_estimators:
            self.params["n_estimators"] = n_estimators

    def fit(self, train):
        y = target(train)
        self.enc = LaneEncoder()
        train = train.assign(lane_te=self.enc.fit_transform(train, y))
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(train[self.features], y, categorical_feature=[c for c in CATS if c in self.features])
        return self

    def predict(self, df):
        df = df.assign(lane_te=self.enc.transform(df))
        return to_rate(self.model.predict(df[self.features]), df)


def metrics(y, p) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    return {"MAE": float(np.mean(np.abs(y - p))), "MAPE_%": float(np.mean(np.abs(y - p) / y) * 100),
            "RMSE": float(np.sqrt(np.mean((y - p) ** 2))), "median_APE_%": float(np.median(np.abs(y - p) / y) * 100)}
