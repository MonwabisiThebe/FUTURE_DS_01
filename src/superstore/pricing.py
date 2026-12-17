"""Discount policy analysis.

Sales are recorded after discount, so for every order line:
    list price revenue = Sales / (1 - Discount)
    cost               = Sales - Profit
    list margin        = (list revenue - cost) / list revenue

A line makes a loss exactly when its discount exceeds its list margin. Capping a
discount at `c` (same quantity, same cost) changes revenue to list * (1 - c).
"""
import numpy as np
import pandas as pd


def add_list_prices(orders: pd.DataFrame) -> pd.DataFrame:
    out = orders.copy()
    out["List Sales"] = out["Sales"] / (1 - out["Discount"])
    out["List Margin"] = (out["List Sales"] - out["Cost"]) / out["List Sales"]
    return out


def apply_caps(orders: pd.DataFrame, caps) -> pd.DataFrame:
    """Recompute sales and profit with discounts capped.

    `caps` is either one number (a flat cap) or a mapping of sub-category -> cap.
    Quantity and cost are held fixed; only the price changes.
    """
    df = add_list_prices(orders)
    if isinstance(caps, (int, float)):
        cap = pd.Series(float(caps), index=df.index)
    else:
        cap = df["Sub-Category"].map(caps).fillna(1.0)
    df["New Discount"] = np.minimum(df["Discount"], cap)
    df["New Sales"] = df["List Sales"] * (1 - df["New Discount"])
    df["New Profit"] = df["New Sales"] - df["Cost"]
    df["Affected"] = df["Discount"] > cap
    return df


def cap_impact(orders: pd.DataFrame, caps) -> dict:
    """Profit impact of a cap, with a volume-loss range.

    Best case: every affected order still happens at the capped price.
    Worst case: every order containing an affected line is lost entirely.
    """
    df = apply_caps(orders, caps)
    base = df["Profit"].sum()
    same_volume = df["New Profit"].sum()
    affected_orders = df.loc[df["Affected"], "Order ID"].unique()
    in_affected = df["Order ID"].isin(affected_orders)
    lose_all_affected = df.loc[~in_affected, "Profit"].sum()
    return {
        "lines affected %": 100 * df["Affected"].mean(),
        "orders affected": len(affected_orders),
        "baseline profit": base,
        "profit, same volume": same_volume,
        "profit, all affected orders lost": lose_all_affected,
        "change, same volume": same_volume - base,
        "change, all affected orders lost": lose_all_affected - base,
    }


def volume_curve(orders: pd.DataFrame, caps, steps: int = 11) -> pd.DataFrame:
    """Profit if a share `v` of affected orders is lost (0 = none lost, 1 = all lost)."""
    df = apply_caps(orders, caps)
    affected_orders = df.loc[df["Affected"], "Order ID"].unique()
    in_affected = df["Order ID"].isin(affected_orders)
    keep = df.loc[~in_affected, "Profit"].sum()
    capped_affected = df.loc[in_affected, "New Profit"].sum()
    v = np.linspace(0, 1, steps)
    return pd.DataFrame({"share of affected orders lost": v,
                         "profit": keep + (1 - v) * capped_affected})


def discount_guardrails(orders: pd.DataFrame, buffer: float = 0.05) -> pd.DataFrame:
    """Break-even discount per sub-category and a recommended cap.

    Break-even discount = median list margin. Recommended cap = break-even minus
    a safety buffer, rounded down to the nearest 5 points and never below 0.
    """
    df = add_list_prices(orders)
    g = df.groupby("Sub-Category")
    table = pd.DataFrame({
        "Order lines": g.size(),
        "Break-even discount %": 100 * g["List Margin"].median(),
        "Average discount given %": 100 * g["Discount"].mean(),
        "Lines sold at a loss %": 100 * g.apply(lambda x: (x["Profit"] < 0).mean(),
                                                include_groups=False),
        "Profit": g["Profit"].sum(),
    })
    cap = np.floor((table["Break-even discount %"] / 100 - buffer) * 20) / 20
    table["Recommended cap %"] = 100 * cap.clip(lower=0)
    return table.sort_values("Lines sold at a loss %", ascending=False)
