"""Loading and cleaning the Superstore order lines."""
from pathlib import Path

import pandas as pd

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "Sample - Superstore.csv"


def load_orders(path: str | Path = DEFAULT_PATH) -> pd.DataFrame:
    """Return cleaned order lines with parsed dates and a derived cost column.

    Sales are recorded after discount, so the cost of goods is Sales - Profit.
    """
    df = pd.read_csv(path, encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%m/%d/%Y")
    df = df.drop_duplicates()
    df["Cost"] = df["Sales"] - df["Profit"]
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    return df


def monthly_category_sales(orders: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue per category in long format: month, category, sales."""
    monthly = (orders.set_index("Order Date")
                     .groupby("Category")["Sales"]
                     .resample("MS").sum()
                     .rename("sales")
                     .reset_index()
                     .rename(columns={"Order Date": "month", "Category": "category"}))
    return monthly.sort_values(["category", "month"]).reset_index(drop=True)
