import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from superstore.data import load_orders, monthly_category_sales  # noqa: E402
from superstore.forecasting import make_supervised, wape  # noqa: E402
from superstore.pricing import add_list_prices, apply_caps, cap_impact  # noqa: E402


@pytest.fixture(scope="module")
def orders():
    return load_orders()


@pytest.fixture(scope="module")
def supervised(orders):
    return make_supervised(monthly_category_sales(orders))


# ---------- data ---------------------------------------------------------------

def test_data_is_clean(orders):
    assert len(orders) == 9994
    assert orders[["Order Date", "Sales", "Profit", "Discount"]].notna().all().all()
    assert orders["Discount"].between(0, 0.8).all()


def test_monthly_series_preserves_total(orders):
    monthly = monthly_category_sales(orders)
    assert monthly["sales"].sum() == pytest.approx(orders["Sales"].sum())
    assert monthly.groupby("category").size().eq(48).all()


# ---------- forecasting ----------------------------------------------------------

def test_features_use_no_future_data(orders, supervised):
    """Recompute features from data truncated at each origin: they must match."""
    monthly = monthly_category_sales(orders)
    for origin in pd.to_datetime(["2015-06-01", "2016-03-01", "2017-09-01"]):
        truncated = make_supervised(monthly[monthly["month"] <= origin])
        full_rows = supervised[supervised["origin"] == origin].drop(columns="target")
        trunc_rows = truncated[truncated["origin"] == origin].drop(columns="target")
        pd.testing.assert_frame_equal(full_rows.reset_index(drop=True),
                                      trunc_rows.reset_index(drop=True))


def test_targets_are_after_origin(supervised):
    assert (supervised["target_month"] > supervised["origin"]).all()


def test_wape():
    assert wape([100, 100], [100, 100]) == 0
    assert wape([100, 100], [50, 150]) == pytest.approx(0.5)


# ---------- pricing --------------------------------------------------------------

def test_loss_happens_when_discount_exceeds_list_margin(orders):
    df = add_list_prices(orders)
    clear = (df["Profit"].abs() > 0.01)
    predicted_loss = df["Discount"] > df["List Margin"]
    assert (predicted_loss[clear] == (df["Profit"][clear] < 0)).all()


def test_cap_of_100_percent_changes_nothing(orders):
    df = apply_caps(orders, 1.0)
    assert np.allclose(df["New Profit"], df["Profit"])
    assert not df["Affected"].any()


def test_cap_never_lowers_revenue_at_fixed_volume(orders):
    df = apply_caps(orders, 0.2)
    assert (df["New Sales"] >= df["Sales"] - 1e-9).all()
    assert np.allclose(df.loc[~df["Affected"], "New Sales"], df.loc[~df["Affected"], "Sales"])


def test_cap_impact_bounds_are_ordered(orders):
    impact = cap_impact(orders, 0.2)
    assert impact["profit, same volume"] >= impact["profit, all affected orders lost"]
