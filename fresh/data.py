"""Loading, validating and merging the three Fresh Analytics datasets.

No Streamlit imports here, so the same code runs in the app, the notebook and tests.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
MERGED_PATH = ROOT / "data" / "merged" / "merged_sales.csv"
MERGED_COLUMNS = ["date", "item_id", "price", "item_count", "item_name", "kcal", "store_id", "store_name", "revenue"]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read the three original files. Only used to rebuild the merged dataset (python -m fresh.data);
    the app and the repository work from the merged dataset alone."""
    sales = pd.read_csv(raw_dir / "sales.csv", parse_dates=["date"])
    items = pd.read_csv(raw_dir / "items.csv")
    restaurants = pd.read_csv(raw_dir / "restaurants.csv")
    sales["item_count"] = sales["item_count"].astype(int)
    return sales, items, restaurants


def merge_datasets(sales: pd.DataFrame, items: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    """One row per (date, item) with item and store attributes plus revenue and calendar fields."""
    items = items.rename(columns={"id": "item_id", "name": "item_name"})
    restaurants = restaurants.rename(columns={"id": "store_id", "name": "store_name"})
    df = (
        sales.merge(items[["item_id", "item_name", "kcal", "store_id"]], on="item_id", how="left", validate="many_to_one")
        .merge(restaurants, on="store_id", how="left", validate="many_to_one")
    )
    df["revenue"] = df["price"] * df["item_count"]
    df = add_calendar(df)
    return df[MERGED_COLUMNS + [c for c in df.columns if c not in MERGED_COLUMNS]]


def add_calendar(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    d = df[col].dt
    out = df.copy()
    out["year"] = d.year
    out["quarter"] = d.quarter
    out["month"] = d.month
    out["month_name"] = pd.Categorical(d.strftime("%b"), categories=MONTH_ORDER, ordered=True)
    out["day_of_week"] = d.day_of_week
    out["day_name"] = pd.Categorical(d.day_name(), categories=DAY_ORDER, ordered=True)
    return out


def build_merged_file(raw_dir: Path = RAW_DIR, path: Path = MERGED_PATH) -> pd.DataFrame:
    """Brief item c: write the single merged dataset (date, item id, price, item count,
    item name, kcal, store id, store name, plus revenue) to data/merged/merged_sales.csv."""
    merged = merge_datasets(*load_raw(raw_dir))
    path.parent.mkdir(parents=True, exist_ok=True)
    merged[MERGED_COLUMNS].to_csv(path, index=False)
    return merged


DRINK_WORDS = ("cocktail", "juice", "soft drink", "smoothy", "slushy", "martini", "margarita", "cola")
MAIN_WORDS = ("fish", "lamb", "mutton", "pork", "beef", "steak", "salmon", "cod", "trout", "pike", "halibut",
              "sea bass", "oyster", "hamburger", "meal", "dinner", "lunch", "entree", "plate")
MENU_TYPES = ["Mains", "Desserts", "Drinks"]


def menu_type(item_name: str) -> str:
    """Group an item into Mains, Desserts or Drinks from its name (the data has no category column)."""
    n = item_name.lower()
    words = re.findall(r"[a-z]+", n)
    has = lambda w: (w in n) if " " in w else (w in words)  # whole words, so "chocolate" is not "cola"
    if any(has(w) for w in DRINK_WORDS):
        return "Drinks"
    if any(has(w) for w in MAIN_WORDS):
        return "Mains"
    if "cake" in n:
        return "Desserts"
    return "Mains"


def load_merged(path: Path = MERGED_PATH) -> pd.DataFrame:
    """The merged dataset every analysis and model reads from."""
    merged = add_calendar(pd.read_csv(path, parse_dates=["date"]))
    merged["menu_type"] = pd.Categorical(merged["item_name"].map(menu_type), MENU_TYPES)
    return merged


if __name__ == "__main__":
    df = build_merged_file()
    print(f"Wrote {MERGED_PATH.relative_to(RAW_DIR.parents[1])}: {len(df):,} rows, columns {MERGED_COLUMNS}")


# ---------------------------------------------------------------- quality checks
def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per column of the merged dataset: type, completeness, distinct values and an example."""
    cols = MERGED_COLUMNS
    return pd.DataFrame({
        "column": cols,
        "type": [str(df[c].dtype) for c in cols],
        "non-null": [int(df[c].notna().sum()) for c in cols],
        "missing": [int(df[c].isna().sum()) for c in cols],
        "distinct values": [int(df[c].nunique()) for c in cols],
        "example": [str(df[c].iloc[0].date() if c == "date" else df[c].iloc[0]) for c in cols],
    })


def quality_checks(df: pd.DataFrame) -> dict:
    """Facts about the merged dataset that decide how it is used (all computed, nothing assumed)."""
    full_days = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    items, days = df["item_id"].nunique(), df["date"].nunique()
    return {
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "days": days,
        "missing_days": len(full_days.difference(df["date"].unique())),
        "items": items,
        "stores": df["store_id"].nunique(),
        "rows": len(df),
        "full_grid": len(df) == items * days,
        "duplicate_date_item": int(df.duplicated(["date", "item_id"]).sum()),
        "missing_values": int(df[MERGED_COLUMNS].isna().sum().sum()),
        "zero_share": float((df["item_count"] == 0).mean()),
        "negative_counts": int((df["item_count"] < 0).sum()),
        "items_with_price_changes": int((df.groupby("item_id")["price"].nunique() > 1).sum()),
        "items_in_several_stores": int((df.groupby("item_id")["store_id"].nunique() > 1).sum()),
        "revenue_mismatch": int((~np.isclose(df["revenue"], df["price"] * df["item_count"])).sum()),
    }


def iqr_outliers(values: pd.Series, k: float = 1.5) -> pd.Series:
    """Boolean mask of points outside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = values.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (values < q1 - k * iqr) | (values > q3 + k * iqr)


def daily_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Daily revenue and units across all restaurants, with outlier flags."""
    daily = df.groupby("date", as_index=False)[["revenue", "item_count"]].sum()
    daily["revenue_outlier"] = iqr_outliers(daily["revenue"])
    # Day-of-week + month aware check: a big Saturday in July is normal, a big Tuesday in January is not.
    grp = daily.groupby([daily["date"].dt.month, daily["date"].dt.day_of_week])["revenue"]
    z = (daily["revenue"] - grp.transform("mean")) / grp.transform("std")
    daily["seasonal_z"] = z
    daily["seasonal_outlier"] = z.abs() > 3
    return daily
