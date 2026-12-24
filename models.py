"""Feature engineering, model comparison and the next-year forecast.

Brief: build Linear Regression, Random Forest and XGBoost on calendar features,
hold out the last six months, compare by RMSE, and forecast the next year with
the best model. Calendar features only, so a forecast needs no future sales.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBRegressor

ORIGIN = pd.Timestamp("2019-01-01")
TEST_MONTHS = 6

FEATURES = [
    "day_of_week", "is_weekend", "day_of_month", "day_of_year", "week_of_year",
    "month", "quarter", "year", "is_month_start", "is_month_end", "t", "doy_sin", "doy_cos",
]
FEATURE_NOTES = {
    "day_of_week": "0 = Monday … 6 = Sunday",
    "is_weekend": "1 on Saturday and Sunday",
    "day_of_month": "1–31",
    "day_of_year": "1–366",
    "week_of_year": "ISO week number",
    "month": "1–12",
    "quarter": "1–4",
    "year": "calendar year",
    "is_month_start": "1 on the first day of a month",
    "is_month_end": "1 on the last day of a month",
    "t": "days since 1 Jan 2019 (the trend clock)",
    "doy_sin": "smooth yearly cycle (sine of day of year)",
    "doy_cos": "smooth yearly cycle (cosine of day of year)",
}
# Trees cannot extrapolate a clock, so the trend-adjusted wrapper hides these from them.
TREND_FEATURES = ["t", "year"]

MODEL_NAMES = ["Linear Regression", "Random Forest", "XGBoost"]
BASELINE = "Seasonal naive"


def make_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    dates = pd.DatetimeIndex(dates)
    doy = dates.day_of_year
    f = pd.DataFrame(index=dates)
    f["day_of_week"] = dates.day_of_week
    f["is_weekend"] = (dates.day_of_week >= 5).astype(int)
    f["day_of_month"] = dates.day
    f["day_of_year"] = doy
    f["week_of_year"] = dates.isocalendar().week.astype(int).to_numpy()
    f["month"] = dates.month
    f["quarter"] = dates.quarter
    f["year"] = dates.year
    f["is_month_start"] = dates.is_month_start.astype(int)
    f["is_month_end"] = dates.is_month_end.astype(int)
    f["t"] = (dates - ORIGIN).days
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f[FEATURES]


def daily_series(df: pd.DataFrame, target: str = "revenue", store: str | None = None) -> pd.Series:
    """Daily total of `target` ('revenue' or 'item_count'), optionally for one restaurant; gaps filled with 0."""
    sub = df if store is None else df[df["store_name"] == store]
    s = sub.groupby("date")[target].sum()
    full = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    return s.reindex(full, fill_value=0.0).astype(float).rename(target)


def split_last_months(series: pd.Series, months: int = TEST_MONTHS) -> pd.Timestamp:
    """First date of the hold-out window: the last `months` calendar months."""
    last = series.index.max()
    return (last - pd.DateOffset(months=months)) + pd.Timedelta(days=1)


# ------------------------------------------------------------------ models
class TrendAdjusted(BaseEstimator, RegressorMixin):
    """Remove an exponential growth trend, let the base model learn the seasonal shape.

    Tree models predict at most the largest value they have seen, so on a growing
    business they under-forecast the future. Here a log-linear trend is fitted to
    monthly means, the target is divided by that growth factor, and the tree is
    trained without the clock features. Predictions are multiplied back.
    """

    def __init__(self, base=None):
        self.base = base

    def _growth(self, t):
        return np.exp(self.slope_ * (np.asarray(t, dtype=float) - self.t0_))

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        t = X["t"].to_numpy(dtype=float)
        monthly = pd.DataFrame({"t": t, "y": y, "m": X["year"].to_numpy() * 12 + X["month"].to_numpy()}).groupby("m").mean()
        floor = max(monthly["y"].max() * 1e-3, 1e-6)
        slope, _ = np.polyfit(monthly["t"], np.log(monthly["y"].clip(lower=floor)), 1)
        self.slope_, self.t0_ = float(slope), float(t.max())
        self.base_ = clone(self.base).fit(X.drop(columns=TREND_FEATURES), y / self._growth(t))
        return self

    def predict(self, X):
        return self.base_.predict(X.drop(columns=TREND_FEATURES)) * self._growth(X["t"])


def weekday_month(X: pd.DataFrame) -> pd.DataFrame:
    """One combined category per (weekday, month) pair, e.g. 4_07 = Fridays in July."""
    return (X["day_of_week"].astype(str) + "_" + X["month"].astype(str).str.zfill(2)).to_frame("weekday_month")


def build_model(name: str, trend_adjust: bool = True, seed: int = 42):
    if name == "Linear Regression":
        # Multiplicative calendar model: log(1 + sales) = weekday-in-month effect + trend + yearly cycle.
        # - One-hot weekday × month (84 cells) lets the weekly shape change through the year
        #   (summer Fridays rise more than winter Mondays).
        # - The log target makes every effect a percentage, so swings grow with the business,
        #   and the linear trend in log space is steady percentage growth.
        pre = ColumnTransformer(
            [("cal", make_pipeline(FunctionTransformer(weekday_month), OneHotEncoder(drop="first", handle_unknown="ignore")),
              ["day_of_week", "month"]),
             ("num", "passthrough", ["t", "doy_sin", "doy_cos"])],
        )
        return TransformedTargetRegressor(regressor=make_pipeline(pre, LinearRegression()),
                                          func=np.log1p, inverse_func=np.expm1)
    if name == "Random Forest":
        base = RandomForestRegressor(n_estimators=400, min_samples_leaf=2, max_features=0.7, random_state=seed, n_jobs=-1)
    elif name == "XGBoost":
        base = XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=4, subsample=0.8,
                            colsample_bytree=0.8, random_state=seed, n_jobs=2)
    else:
        raise ValueError(f"Unknown model {name!r}")
    return TrendAdjusted(base) if trend_adjust else base


def seasonal_naive(series: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """Same weekday one year (52 weeks) earlier: the bar every model must beat."""
    lagged = series.reindex(pd.DatetimeIndex(dates) - pd.Timedelta(days=364))
    return lagged.to_numpy()


# ------------------------------------------------------------------ evaluation
def rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    nz = y != 0
    return {
        "RMSE": rmse(y, p),
        "MAE": float(np.mean(np.abs(y - p))),
        "MAPE %": float(np.mean(np.abs((y[nz] - p[nz]) / y[nz])) * 100) if nz.any() else np.nan,
        "Bias %": float((p.sum() - y.sum()) / y.sum() * 100) if y.sum() else np.nan,
    }


@dataclass
class Evaluation:
    scores: pd.DataFrame          # one row per model, sorted by RMSE
    predictions: pd.DataFrame     # date index: actual + one column per model, test window only
    test_start: pd.Timestamp
    best_model: str


def evaluate(series: pd.Series, trend_adjust: bool = True, months: int = TEST_MONTHS) -> Evaluation:
    X = make_features(series.index)
    test_start = split_last_months(series, months)
    train, test = series.index < test_start, series.index >= test_start
    preds = pd.DataFrame({"Actual": series[test]})
    for name in MODEL_NAMES:
        model = build_model(name, trend_adjust).fit(X[train], series[train])
        preds[name] = np.clip(model.predict(X[test]), 0, None)
    preds[BASELINE] = seasonal_naive(series, series.index[test])
    rows = [{"Model": c, **metrics(preds["Actual"], preds[c])} for c in preds.columns if c != "Actual"]
    scores = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    best = scores.loc[scores["Model"].isin(MODEL_NAMES), "Model"].iloc[0]
    return Evaluation(scores, preds, test_start, best)


def feature_importance(series: pd.Series, model_name: str, trend_adjust: bool = True,
                       months: int = TEST_MONTHS) -> pd.Series | None:
    """Importance of each calendar feature for a tree model trained on the training window (None for Linear Regression)."""
    if model_name == "Linear Regression":
        return None
    X = make_features(series.index)
    train = series.index < split_last_months(series, months)
    model = build_model(model_name, trend_adjust).fit(X[train], series[train])
    fitted = model.base_ if isinstance(model, TrendAdjusted) else model
    cols = [c for c in FEATURES if not (trend_adjust and c in TREND_FEATURES)]
    imp = pd.Series(fitted.feature_importances_, index=cols)
    return imp / imp.sum()


def calendar_effects(series: pd.Series, months: int = TEST_MONTHS) -> pd.DataFrame:
    """What the Linear Regression learned: expected sales for each weekday in each month, as % of an average day.

    Predicts every day of the last training year with the model fitted on the training window, then
    averages by weekday and month, so trend and yearly cycle are included at that year's level.
    """
    X = make_features(series.index)
    train = series.index < split_last_months(series, months)
    model = build_model("Linear Regression").fit(X[train], series[train])
    ref = pd.date_range(f"{series.index[train].max().year - 1}-01-01", periods=365, freq="D")
    pred = pd.Series(model.predict(make_features(ref)), index=ref)
    t = pred.groupby([ref.day_of_week, ref.month]).mean().unstack()
    return t / pred.mean() * 100


def forecast(series: pd.Series, model_name: str, trend_adjust: bool = True, horizon_days: int | None = None) -> pd.Series:
    """Refit on all history and forecast the next calendar year (or `horizon_days`)."""
    last = series.index.max()
    if horizon_days is None:
        end = pd.Timestamp(year=last.year + 1, month=12, day=31)
    else:
        end = last + pd.Timedelta(days=horizon_days)
    future = pd.date_range(last + pd.Timedelta(days=1), end, freq="D")
    model = build_model(model_name, trend_adjust).fit(make_features(series.index), series)
    return pd.Series(np.clip(model.predict(make_features(future)), 0, None), index=future, name=model_name)
