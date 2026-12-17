"""Direct multi-horizon monthly revenue forecasting with a rolling-origin backtest.

For a forecast made at the end of month `origin` for month `origin + h`, every
feature is computed from data up to and including `origin` only. This rules out
look-ahead leakage by construction, and `tests/test_forecasting.py` checks it.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HORIZONS = (1, 2, 3)
NUMERIC = ["lag_same_month_last_year", "mean_last_3", "mean_last_12",
           "yoy_growth", "horizon", "month_sin", "month_cos"]
CATEGORICAL = ["category"]


def make_supervised(monthly: pd.DataFrame, horizons=HORIZONS) -> pd.DataFrame:
    """Turn a long monthly series into (origin, horizon) training rows.

    A row needs 12 months of history before its origin plus a known target.
    Rows with an unknown target (beyond the data) are kept with target NaN so
    they can be used for future forecasts.
    """
    rows = []
    for cat, g in monthly.groupby("category"):
        s = g.set_index("month")["sales"].asfreq("MS", fill_value=0.0)
        months = s.index
        for i in range(12, len(months)):
            origin = months[i]
            hist = s.iloc[: i + 1]                       # data up to and including origin
            prev_year = s.iloc[max(0, i - 23): i - 11]   # the 12 months before the last 12
            last_12 = hist.iloc[-12:]
            growth = last_12.sum() / prev_year.sum() - 1 if prev_year.sum() > 0 else 0.0
            for h in horizons:
                target_month = origin + pd.DateOffset(months=h)
                same_month_ly = target_month - pd.DateOffset(months=12)
                if same_month_ly > origin:               # would need future data
                    continue
                target = s.get(target_month, np.nan) if target_month <= months[-1] else np.nan
                rows.append({
                    "category": cat, "origin": origin, "target_month": target_month,
                    "horizon": h,
                    "lag_same_month_last_year": s[same_month_ly],
                    "mean_last_3": hist.iloc[-3:].mean(),
                    "mean_last_12": last_12.mean(),
                    "yoy_growth": growth if i >= 23 else 0.0,
                    "month_sin": np.sin(2 * np.pi * target_month.month / 12),
                    "month_cos": np.cos(2 * np.pi * target_month.month / 12),
                    "target": target,
                })
    return pd.DataFrame(rows)


# ---------- models -----------------------------------------------------------

def seasonal_naive(X: pd.DataFrame) -> np.ndarray:
    """Same month last year."""
    return X["lag_same_month_last_year"].to_numpy()


def seasonal_naive_growth(X: pd.DataFrame) -> np.ndarray:
    """Same month last year, scaled by the trailing year-on-year growth."""
    return (X["lag_same_month_last_year"] * (1 + X["yoy_growth"])).to_numpy()


def _prep(scale: bool) -> ColumnTransformer:
    num = StandardScaler() if scale else "passthrough"
    return ColumnTransformer([("num", num, NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


@dataclass
class LogTargetModel:
    """Wraps a scikit-learn regressor so it learns log(1 + sales)."""
    pipeline: Pipeline

    def fit(self, X, y):
        self.pipeline.fit(X, np.log1p(y))
        return self

    def predict(self, X):
        return np.expm1(self.pipeline.predict(X)).clip(min=0)


def make_ml_models() -> dict:
    return {
        "Ridge regression": lambda: LogTargetModel(Pipeline([("prep", _prep(True)),
                                                             ("m", Ridge(alpha=1.0))])),
        "Gradient boosting": lambda: LogTargetModel(Pipeline([
            ("prep", _prep(False)),
            ("m", HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=3,
                                                min_samples_leaf=10, random_state=42))])),
    }


# ---------- evaluation --------------------------------------------------------

def wape(actual, predicted) -> float:
    """Weighted absolute percentage error: total absolute error / total actual."""
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    return float(np.abs(actual - predicted).sum() / np.abs(actual).sum())


def backtest(supervised: pd.DataFrame, origins) -> pd.DataFrame:
    """Rolling-origin backtest.

    At each origin the ML models are trained only on rows whose target month is
    at or before that origin, then predict the next 1-3 months.
    """
    known = supervised.dropna(subset=["target"])
    out = []
    for origin in origins:
        train = known[known["target_month"] <= origin]
        test = known[known["origin"] == origin]
        if test.empty:
            continue
        preds = {"Seasonal naive": seasonal_naive(test),
                 "Seasonal naive + growth": seasonal_naive_growth(test)}
        for name, factory in make_ml_models().items():
            preds[name] = factory().fit(train, train["target"]).predict(test)
        preds["Blend (boosting + seasonal naive)"] = (preds["Gradient boosting"]
                                                      + preds["Seasonal naive"]) / 2
        for name, p in preds.items():
            out.append(test[["category", "origin", "target_month", "horizon", "target"]]
                       .assign(model=name, prediction=p))
    return pd.concat(out, ignore_index=True)


def total_level(results: pd.DataFrame) -> pd.DataFrame:
    """Sum category forecasts to company-level monthly revenue."""
    return (results.groupby(["model", "origin", "target_month", "horizon"], as_index=False)
                   [["target", "prediction"]].sum())


def score(results: pd.DataFrame) -> pd.DataFrame:
    """WAPE per model, overall and by horizon (lower is better)."""
    overall = results.groupby("model").apply(lambda g: wape(g["target"], g["prediction"]),
                                             include_groups=False).rename("WAPE (all)")
    by_h = (results.groupby(["model", "horizon"])
                   .apply(lambda g: wape(g["target"], g["prediction"]), include_groups=False)
                   .unstack())
    by_h.columns = [f"WAPE (h={h})" for h in by_h.columns]
    return pd.concat([overall, by_h], axis=1).sort_values("WAPE (all)")
