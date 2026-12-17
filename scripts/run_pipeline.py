"""Run the full project end to end: backtest, final forecast, discount policy.

Usage (from the repository root):
    python scripts/run_pipeline.py
Outputs go to reports/ and models/.
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from superstore.data import load_orders, monthly_category_sales  # noqa: E402
from superstore.forecasting import (backtest, make_ml_models, make_supervised,  # noqa: E402
                                    score, seasonal_naive, total_level)
from superstore.pricing import cap_impact, discount_guardrails  # noqa: E402

BACKTEST_ORIGINS = pd.date_range("2016-01-01", "2017-11-01", freq="MS")


def main():
    reports, models = ROOT / "reports", ROOT / "models"
    reports.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)

    orders = load_orders()
    supervised = make_supervised(monthly_category_sales(orders))

    # 1. Rolling-origin backtest
    results = backtest(supervised, BACKTEST_ORIGINS)
    results.to_csv(reports / "backtest_predictions.csv", index=False)
    category_scores = score(results)
    total_scores = score(total_level(results))

    # 2. Final model on all known data, forecasting Jan-Mar 2018
    known = supervised.dropna(subset=["target"])
    future = supervised[supervised["target"].isna() & (supervised["origin"] == known["target_month"].max())]
    gbm = make_ml_models()["Gradient boosting"]().fit(known, known["target"])
    joblib.dump(gbm, models / "revenue_forecaster.joblib")
    forecast = future[["category", "target_month", "horizon"]].assign(
        gradient_boosting=gbm.predict(future), seasonal_naive=seasonal_naive(future))
    forecast["blend"] = (forecast["gradient_boosting"] + forecast["seasonal_naive"]) / 2
    forecast.to_csv(reports / "forecast_next_3_months.csv", index=False)

    # 3. Discount policy
    guardrails = discount_guardrails(orders)
    guardrails.to_csv(reports / "discount_guardrails.csv")
    flat_cap = cap_impact(orders, 0.20)

    metrics = {
        "backtest_origins": [str(BACKTEST_ORIGINS[0].date()), str(BACKTEST_ORIGINS[-1].date())],
        "category_level_wape": category_scores["WAPE (all)"].round(4).to_dict(),
        "company_level_wape": total_scores["WAPE (all)"].round(4).to_dict(),
        "discount_cap_20pct": {k: round(float(v), 2) for k, v in flat_cap.items()},
    }
    (reports / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
