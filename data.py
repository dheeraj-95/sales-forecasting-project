"""Loading, validating and merging the three Fresh Analytics datasets.

No Streamlit imports here, so the same code runs in the app, the notebook and tests.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
MERGED_PATH = Path(__file__).resolve().parent / "data" / "merged" / "merged_sales.csv"
MERGED_COLUMNS = ["date", "item_id", "price", "item_count", "item_name", "kcal", "store_id", "store_name", "revenue"]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTH_ORDER = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def raw_available(raw_dir: Path = RAW_DIR) -> bool:
    return all((raw_dir / f).exists() for f in ("sales.csv", "items.csv", "restaurants.csv"))


def load_raw(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (sales, items, restaurants) with the delivered columns.

    The repository only ships the merged dataset. It holds every column of the three
    source files, so when data/raw/ is absent the source tables are rebuilt from it exactly.
    """
    if not raw_available(raw_dir):
        return split_merged(pd.read_csv(MERGED_PATH, parse_dates=["date"]))
    sales = pd.read_csv(raw_dir / "sales.csv", parse_dates=["date"])
    items = pd.read_csv(raw_dir / "items.csv")
    restaurants = pd.read_csv(raw_dir / "restaurants.csv")
    sales["item_count"] = sales["item_count"].astype(int)
    return sales, items, restaurants


def split_merged(merged: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Inverse of merge_datasets: recover sales, items and restaurants from the merged rows."""
    sales = merged[["date", "item_id", "price", "item_count"]].reset_index(drop=True)
    items = (merged.drop_duplicates("item_id")
             [["item_id", "store_id", "item_name", "kcal", "price"]]
             .rename(columns={"item_id": "id", "item_name": "name", "price": "cost"})
             .sort_values("id").reset_index(drop=True))
    restaurants = (merged.drop_duplicates("store_id")[["store_id", "store_name"]]
                   .rename(columns={"store_id": "id", "store_name": "name"}).sort_values("id").reset_index(drop=True))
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
    """Group an item into Mains, Desserts or Drinks from its name (items.csv has no category column)."""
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
    """The merged dataset every analysis and model reads from. Built from the raw files if missing."""
    merged = build_merged_file(path=path) if not path.exists() else add_calendar(pd.read_csv(path, parse_dates=["date"]))
    merged["menu_type"] = pd.Categorical(merged["item_name"].map(menu_type), MENU_TYPES)
    return merged


if __name__ == "__main__":
    df = build_merged_file()
    print(f"Wrote {MERGED_PATH.relative_to(RAW_DIR.parents[1])}: {len(df):,} rows, columns {MERGED_COLUMNS}")


# ---------------------------------------------------------------- quality checks
def structure_summary(sales: pd.DataFrame, items: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, frame in [("sales.csv", sales), ("items.csv", items), ("restaurants.csv", restaurants)]:
        rows.append({
            "dataset": name,
            "rows": len(frame),
            "columns": frame.shape[1],
            "column names": ", ".join(frame.columns),
            "missing values": int(frame.isna().sum().sum()),
            "duplicate rows": int(frame.duplicated().sum()),
        })
    return pd.DataFrame(rows)


def quality_checks(sales: pd.DataFrame, items: pd.DataFrame) -> dict:
    """Facts that decide how the data is cleaned (all computed, nothing assumed)."""
    priced = sales.merge(items[["id", "cost"]], left_on="item_id", right_on="id")
    full_days = pd.date_range(sales["date"].min(), sales["date"].max(), freq="D")
    return {
        "date_min": sales["date"].min(),
        "date_max": sales["date"].max(),
        "days": sales["date"].nunique(),
        "missing_days": len(full_days.difference(sales["date"].unique())),
        "duplicate_date_item": int(sales.duplicated(["date", "item_id"]).sum()),
        "zero_share": float((sales["item_count"] == 0).mean()),
        "negative_counts": int((sales["item_count"] < 0).sum()),
        "price_mismatch": int((~np.isclose(priced["price"], priced["cost"])).sum()),
        "unknown_items": int((~sales["item_id"].isin(items["id"])).sum()),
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
