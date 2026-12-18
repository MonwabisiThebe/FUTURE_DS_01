"""Interactive dashboard: sales overview, revenue forecasts and a discount-cap simulator.

Run locally:  streamlit run streamlit_app.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from superstore.data import load_orders, monthly_category_sales  # noqa: E402
from superstore.forecasting import backtest, make_supervised, score, total_level  # noqa: E402
from superstore.pricing import cap_impact, discount_guardrails, volume_curve  # noqa: E402

BLUE, RED, GREY = "#5A7DA0", "#C55A5A", "#B0B0B0"
COLORS = {"Furniture": "#5A7DA0", "Office Supplies": "#8FB996", "Technology": "#C55A5A"}
MONEY = ticker.FuncFormatter(lambda x, _: f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}")
MONEY_K = ticker.FuncFormatter(lambda x, _: f"-${abs(x) / 1000:,.0f}k" if x < 0 else f"${x / 1000:,.0f}k")

st.set_page_config(page_title="Superstore: Forecasting & Discount Policy", layout="wide")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


# ---------- data (cached) ------------------------------------------------------

@st.cache_data
def get_orders() -> pd.DataFrame:
    return load_orders()


@st.cache_data
def get_backtest() -> pd.DataFrame:
    saved = ROOT / "reports" / "backtest_predictions.csv"
    if saved.exists():
        df = pd.read_csv(saved, parse_dates=["origin", "target_month"])
    else:  # rebuild if the pipeline has not been run
        supervised = make_supervised(monthly_category_sales(get_orders()))
        df = backtest(supervised, pd.date_range("2016-01-01", "2017-11-01", freq="MS"))
    return df


@st.cache_data
def get_forecast() -> pd.DataFrame | None:
    saved = ROOT / "reports" / "forecast_next_3_months.csv"
    return pd.read_csv(saved, parse_dates=["target_month"]) if saved.exists() else None


def money(x: float) -> str:
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


orders = get_orders()

st.sidebar.title("Superstore analytics")
page = st.sidebar.radio("Page", ["Sales overview", "Revenue forecast", "Discount simulator"])
st.sidebar.caption("Data: Sample Superstore, 2014–2017 (9,994 order lines).")
st.sidebar.markdown("[Source code on GitHub](https://github.com/MonwabisiThebe/FUTURE_DS_01)")


# ---------- page 1: sales overview ------------------------------------------------

if page == "Sales overview":
    st.title("Sales overview")
    c1, c2, c3 = st.columns(3)
    years = sorted(orders["Year"].unique())
    year_range = c1.slider("Years", int(years[0]), int(years[-1]), (int(years[0]), int(years[-1])))
    regions = c2.multiselect("Regions", sorted(orders["Region"].unique()),
                             default=sorted(orders["Region"].unique()))
    categories = c3.multiselect("Categories", sorted(orders["Category"].unique()),
                                default=sorted(orders["Category"].unique()))

    df = orders[orders["Year"].between(*year_range) & orders["Region"].isin(regions)
                & orders["Category"].isin(categories)]
    if df.empty:
        st.warning("No orders match these filters.")
        st.stop()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Revenue", money(df["Sales"].sum()))
    k2.metric("Profit", money(df["Profit"].sum()))
    k3.metric("Profit margin", f"{df['Profit'].sum() / df['Sales'].sum():.1%}")
    k4.metric("Order lines at a loss", f"{(df['Profit'] < 0).mean():.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Monthly revenue")
        monthly = df.set_index("Order Date").resample("MS")["Sales"].sum()
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.plot(monthly.index, monthly.values, color=BLUE, marker="o", markersize=3)
        ax.yaxis.set_major_formatter(MONEY_K)
        fig.tight_layout()
        st.pyplot(fig)
    with right:
        st.subheader("Profit by sub-category")
        sub = df.groupby("Sub-Category")["Profit"].sum().sort_values()
        fig, ax = plt.subplots(figsize=(7, 3.6 + len(sub) * 0.08))
        ax.barh(sub.index, sub.values, color=[RED if v < 0 else BLUE for v in sub.values])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.xaxis.set_major_formatter(MONEY)
        fig.tight_layout()
        st.pyplot(fig)

    st.subheader("Region and category summary")
    summary = (df.groupby(["Region", "Category"])
                 .agg(Revenue=("Sales", "sum"), Profit=("Profit", "sum"),
                      AvgDiscount=("Discount", "mean")))
    summary["Margin %"] = (summary["Profit"] / summary["Revenue"] * 100).round(1)
    summary["Avg discount %"] = (summary.pop("AvgDiscount") * 100).round(1)
    st.dataframe(summary.style.format({"Revenue": "${:,.0f}", "Profit": "${:,.0f}",
                                       "Margin %": "{:.1f}", "Avg discount %": "{:.1f}"}))


# ---------- page 2: revenue forecast ----------------------------------------------

elif page == "Revenue forecast":
    st.title("Monthly revenue forecast")
    st.markdown("Forecasts are made 1–3 months ahead using only data available at the time. "
                "The backtest replays every month from Jan 2016 to Nov 2017.")
    bt = get_backtest()

    c1, c2 = st.columns(2)
    level = c1.radio("Level", ["Per category", "Company total"], horizontal=True)
    horizon = c2.select_slider("Months ahead", options=[1, 2, 3], value=1)

    data = bt if level == "Per category" else total_level(bt).assign(category="Company total")
    scores = score(data)
    st.subheader("Backtest accuracy (WAPE, lower is better)")
    st.dataframe((scores * 100).round(1).rename(columns=lambda c: c.replace("WAPE", "WAPE %")))

    options = sorted(data["category"].unique())
    series = st.selectbox("Series", options)
    models = st.multiselect("Models", sorted(data["model"].unique()),
                            default=["Blend (boosting + seasonal naive)", "Seasonal naive"])
    view = data[(data["category"] == series) & (data["horizon"] == horizon)]
    actual = view.drop_duplicates("target_month").set_index("target_month")["target"]

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(actual.index, actual.values, color="black", marker="o", markersize=3, label="Actual")
    for m in models:
        mv = view[view["model"] == m].set_index("target_month")["prediction"]
        ax.plot(mv.index, mv.values, linewidth=2, label=m)
    ax.yaxis.set_major_formatter(MONEY_K)
    ax.set_title(f"{series}: forecast {horizon} month(s) ahead vs actual")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    st.pyplot(fig)

    forecast = get_forecast()
    if forecast is not None:
        st.subheader("Forecast for January–March 2018 (blend)")
        table = forecast.pivot(index="target_month", columns="category", values="blend")
        table["Total"] = table.sum(axis=1)
        table.index = table.index.strftime("%b %Y")
        st.dataframe(table.style.format("${:,.0f}"))
        st.caption("Backtest error is about 20–30%, so plan with a range around these numbers.")
    else:
        st.info("Run `python scripts/run_pipeline.py` to generate the 2018 forecast.")


# ---------- page 3: discount simulator ----------------------------------------------

else:
    st.title("Discount cap simulator")
    st.markdown(
        "Sales are recorded after discount, so list price, cost and margin can be recovered for every "
        "order line. Choose a cap to see what it would have done to profit over 2014–2017. "
        "**Quantity and cost stay fixed; only the price changes.**")

    c1, c2 = st.columns(2)
    cap_pct = c1.slider("Maximum discount allowed (%)", 0, 80, 20, step=5)
    lost_pct = c2.slider("Share of affected orders lost because of the cap (%)", 0, 100, 0, step=5,
                         help="0% = customers accept the higher price; 100% = every order "
                              "containing a capped line is lost entirely.")
    cap = cap_pct / 100

    impact = cap_impact(orders, cap)
    curve = volume_curve(orders, cap, steps=21)
    profit_now = float(curve.loc[(curve["share of affected orders lost"] - lost_pct / 100).abs()
                                 .idxmin(), "profit"])
    base = impact["baseline profit"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Current profit", money(base))
    k2.metric("Profit with this cap", money(profit_now), delta=money(profit_now - base))
    k3.metric("Order lines affected", f"{impact['lines affected %']:.1f}%")
    k4.metric("Orders affected", f"{impact['orders affected']:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Profit vs orders lost")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(curve["share of affected orders lost"] * 100, curve["profit"], color=BLUE, linewidth=2.5)
        ax.axhline(base, color=RED, linestyle="--", label="Current profit")
        ax.scatter([lost_pct], [profit_now], color=BLUE, s=60, zorder=3)
        ax.yaxis.set_major_formatter(MONEY_K)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Share of affected orders lost (%)")
        ax.legend(loc="lower left")
        fig.tight_layout()
        st.pyplot(fig)
    with right:
        st.subheader("Profit change by cap level")
        levels = list(range(5, 85, 5))
        rows = [cap_impact(orders, c / 100) for c in levels]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(levels, [r["change, same volume"] for r in rows], color=BLUE, marker="o",
                markersize=3, label="Same volume")
        ax.plot(levels, [r["change, all affected orders lost"] for r in rows], color=GREY,
                marker="o", markersize=3, label="All affected orders lost")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.axvline(cap_pct, color=RED, linestyle=":", linewidth=1.5)
        ax.yaxis.set_major_formatter(MONEY_K)
        ax.set_xlabel("Discount cap (%)")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        worst = [r["change, all affected orders lost"] for r in rows]
        best_cap = levels[max(range(len(worst)), key=worst.__getitem__)]
        st.caption(f"Even in the worst case, profit is highest with a {best_cap}% cap "
                   f"({money(max(worst))} more than today). Below that, the cap starts cutting "
                   "into orders that are profitable.")

    st.subheader("Discount guardrails per sub-category")
    st.caption("Break-even discount = median list margin. Recommended cap = break-even minus 5 points.")
    st.dataframe(discount_guardrails(orders).style.format(
        {"Profit": "${:,.0f}", "Order lines": "{:,}", "Break-even discount %": "{:.1f}",
         "Average discount given %": "{:.1f}", "Lines sold at a loss %": "{:.1f}",
         "Recommended cap %": "{:.0f}"}))
