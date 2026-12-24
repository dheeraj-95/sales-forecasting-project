"""Fresh Analytics: restaurant sales EDA and next-year demand forecast (Streamlit)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import analysis as an
import data
import models

st.set_page_config(page_title="Fresh Analytics · Sales Forecasting", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ cached data
@st.cache_data(show_spinner="Loading sales data…")
def load():
    sales, items, restaurants = data.load_raw()   # raw files: only for the data-quality checks
    merged = data.load_merged()                    # data/merged/merged_sales.csv: used by every analysis and model
    return sales, items, restaurants, merged, data.daily_totals(merged)


@st.cache_data(show_spinner="Training and scoring models on the last 6 months…")
def run_evaluation(target: str, store: str | None, trend_adjust: bool):
    _, _, _, merged, _ = load()
    series = models.daily_series(merged, target, store)
    return series, models.evaluate(series, trend_adjust)


@st.cache_data(show_spinner="Refitting on all history and forecasting next year…")
def run_forecast(target: str, store: str | None, model_name: str, trend_adjust: bool) -> pd.Series:
    _, _, _, merged, _ = load()
    return models.forecast(models.daily_series(merged, target, store), model_name, trend_adjust)


def money(v: float) -> str:
    return f"${v:,.0f}"


def chart(fig, **kw):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, **kw)


def measure_picker(key: str) -> str:
    label = st.segmented_control("Measure", ["Revenue", "Units sold"], default="Revenue", key=key)
    return "item_count" if label == "Units sold" else "revenue"


sales, items, restaurants, merged, daily = load()


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("Restaurant sales: what happened and what's next")
    st.caption("Fresh Analytics · six restaurants, 100 menu items, daily sales 1 Jan 2019 – 31 Dec 2021")

    yt = an.yearly_table(daily)
    summ = an.store_summary(merged)
    c = st.columns(5)
    c[0].metric("Total revenue", money(merged["revenue"].sum()))
    c[1].metric("Units sold", f"{merged['item_count'].sum():,.0f}")
    c[2].metric("2021 vs 2020 revenue", money(yt.loc[2021, "revenue"]), f"{yt.loc[2021, 'revenue growth %']:+.1f}%")
    c[3].metric("Top restaurant", summ.index[0], f"{summ['revenue share %'].iloc[0]:.1f}% of revenue", delta_color="off")
    c[4].metric("Avg revenue per day", money(daily["revenue"].mean()))

    wd = an.by_weekday(daily)
    q = an.quarterly_avg(daily)
    mon = an.monthly_by_year(daily).mean(axis=1)
    st.subheader("Key findings")
    st.markdown(
        f"""
- **Steady growth.** Revenue rose {yt['revenue growth %'].iloc[1]:+.1f}% in 2020 and {yt['revenue growth %'].iloc[2]:+.1f}% in 2021.
- **Friday and Saturday are the peak.** Sales climb from Monday to {wd.idxmax()} ({money(wd.max())} a day), then drop on {wd.idxmin()} to the week's low ({money(wd.min())}).
- **Summer peak.** {mon.idxmax()} is the strongest month on average and {mon.idxmin()} the weakest; {q['share %'].idxmax()} carries {q['share %'].max():.0f}% of a typical year.
- **One restaurant is the business.** {summ.index[0]} makes {summ['revenue share %'].iloc[0]:.1f}% of revenue; the other five together make {money(summ['revenue'].iloc[1:].sum())} over three years.
- **Forecast.** The best model on the hold-out window is used for 2022; see *Forecasting*.
"""
    )
    chart(an.fig_overall(daily))


def page_preliminary():
    st.title("Preliminary analysis")
    st.markdown("Brief items **a** (import), **b** (shape, structure, outliers) and **c** (merge).")

    st.subheader("a–b. Shape and structure")
    st.dataframe(data.structure_summary(sales, items, restaurants), hide_index=True, width="stretch")
    qc = data.quality_checks(sales, items)
    c = st.columns(4)
    c[0].metric("Days covered", f"{qc['days']:,}", f"{qc['missing_days']} missing", delta_color="off")
    c[1].metric("Duplicate date × item rows", qc["duplicate_date_item"])
    c[2].metric("Rows with zero units", f"{qc['zero_share']:.0%}")
    c[3].metric("Price ≠ item cost", qc["price_mismatch"])
    st.info(
        f"sales.csv is a complete grid: every one of the 100 items has a row for every day "
        f"({qc['date_min']:%d %b %Y} – {qc['date_max']:%d %b %Y}), so {qc['zero_share']:.0%} of rows are days an item "
        f"did not sell. Those zeros are real demand information and are kept. Sale price always equals the item's "
        f"listed cost, and there are no nulls, negative counts or unknown item ids.",
        icon="ℹ️",
    )
    with st.expander("Column types and descriptive statistics"):
        for name, frame in [("sales", sales), ("items", items), ("restaurants", restaurants)]:
            st.markdown(f"**{name}**")
            st.dataframe(frame.describe(include="all").T, width="stretch")

    st.subheader("b. Outliers")
    flagged = daily[daily["revenue_outlier"]]
    seasonal = daily[daily["seasonal_outlier"]]
    col1, col2 = st.columns(2)
    with col1:
        chart(an.fig_daily_box(daily))
    with col2:
        chart(an.fig_item_count_box(merged))
    st.markdown(
        f"""
- A plain IQR rule flags **{len(flagged)}** of {len(daily):,} days on total revenue.
- Compared with days of the same weekday and month, only **{len(seasonal)}** day(s) are more than 3 standard deviations away.
  Busy days are seasonal peaks (summer weekends), not data errors.
- Item-level counts are very skewed: Bob's Diner sells hundreds of units of some items a day while other restaurants sell single units.
  That is the business mix, not noise.

**Decision:** no rows are removed or capped. The models see the real peaks, and RMSE (which punishes large misses) is the right metric for them.
"""
    )
    if len(seasonal):
        st.dataframe(seasonal[["date", "revenue", "item_count", "seasonal_z"]].round(2), hide_index=True)

    st.subheader("c. Merged dataset")
    st.markdown(
        "The three files are joined into **one dataset, `data/merged/merged_sales.csv`**, which every chart and model in "
        "this app reads from: sales ⟶ items on `item_id`, items ⟶ restaurants on `store_id`, plus revenue = price × item_count. "
        "It is rebuilt with `python data.py`."
    )
    fresh = data.merge_datasets(sales, items, restaurants)[data.MERGED_COLUMNS]
    same = len(fresh) == len(merged) and fresh.reset_index(drop=True).equals(merged[data.MERGED_COLUMNS].reset_index(drop=True))
    c = st.columns(3)
    c[0].metric("Rows", f"{len(merged):,}", f"{len(merged) - len(sales):+,} vs sales.csv", delta_color="off")
    c[1].metric("Columns", len(data.MERGED_COLUMNS))
    c[2].metric("Unmatched item or store ids", int(merged[["item_name", "store_name"]].isna().any(axis=1).sum()))
    if not same:
        st.warning("The saved merged file differs from a fresh merge of the raw files. Run `python data.py` to rebuild it.", icon="⚠️")
    st.dataframe(merged[data.MERGED_COLUMNS].head(200), hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    st.download_button("Download merged dataset (CSV)", merged[data.MERGED_COLUMNS].to_csv(index=False).encode(),
                       "merged_sales.csv", "text/csv")


def page_patterns():
    st.title("Sales patterns")
    st.markdown("Brief items **a–d**: overall trend, day of week, month of year, quarter.")
    m = measure_picker("patterns_measure")
    label = "revenue" if m == "revenue" else "units"

    st.subheader("a. Overall sales")
    chart(an.fig_overall(daily, m))
    yt = an.yearly_table(daily)
    c1, c2 = st.columns([2, 3])
    c1.dataframe(yt.style.format({"revenue": "${:,.0f}", "units": "{:,.0f}", "revenue growth %": "{:+.1f}"}),
                 width="stretch")
    c2.markdown(
        f"Sales follow a **repeating yearly wave** on a **rising trend**: the summer peak is higher every year, and "
        f"annual revenue grew from {money(yt['revenue'].iloc[0])} (2019) to {money(yt['revenue'].iloc[-1])} (2021). "
        f"The thin daily line also shows a strong weekly rhythm."
    )

    st.subheader("b. Day of week")
    wd = an.by_weekday(daily, m)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_weekday(daily, m))
    top2 = wd.nlargest(2)
    uplift = top2.mean() / wd.drop(top2.index).mean() - 1
    rising = bool((wd.loc["Monday":"Friday"].diff().dropna() > 0).all())
    c2.markdown(
        f"- Highest: **{wd.idxmax()}**, lowest: **{wd.idxmin()}**.\n"
        f"- {top2.index[0]} and {top2.index[1]} average **{uplift:+.0%}** {label} vs the other five days.\n"
        + (f"- Daily {label} rises every day from Monday to Friday, then falls sharply on Sunday. "
           "Staffing and prep should follow the same curve." if rising else "")
    )

    st.subheader("c. Month of year")
    p = an.monthly_by_year(daily, m)
    chart(an.fig_monthly(daily, m))
    avg = p.mean(axis=1)
    years = list(p.columns)
    beats = [f"{b} beat {a} in {(p[b] > p[a]).sum()} of 12 months" for a, b in zip(years, years[1:])]
    st.markdown(
        f"Every year has the same shape: low in winter, rising through spring to a peak in **{avg.idxmax()}**, "
        f"then falling to a low in **{avg.idxmin()}**. On average the peak month is {avg.max() / avg.min():.1f}× the weakest. "
        f"Growth is broad-based, not one good season: {' and '.join(beats)}."
    )

    st.subheader("d. Quarters (averaged over the three years)")
    q = an.quarterly_avg(daily, m)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_quarterly(daily, m))
    c2.dataframe(q.style.format({"mean": "{:,.0f}", "min": "{:,.0f}", "max": "{:,.0f}", "share %": "{:.1f}"}),
                 width="stretch")
    c2.markdown(f"**{q['share %'].idxmax()}** is the strongest quarter ({q['share %'].max():.0f}% of a typical year) and "
                f"**{q['share %'].idxmin()}** the weakest ({q['share %'].min():.0f}%). Q2 and Q3 together carry the summer season.")


def page_restaurants():
    st.title("Restaurants and menu")
    st.markdown("Brief items **e–h**.")
    m = measure_picker("rest_measure")

    st.subheader("e. Restaurant performance")
    summ = an.store_summary(merged)
    c1, c2 = st.columns([2, 3])
    with c1:
        chart(an.fig_store_totals(merged, m))
    c2.dataframe(summ.style.format({"revenue": "${:,.0f}", "units": "{:,.0f}", "revenue per day": "${:,.2f}",
                                    "units per day": "{:,.1f}", "revenue share %": "{:.2f}", "avg price per unit": "${:,.2f}"}),
                 width="stretch")
    st.markdown(f"**{summ.index[0]}** had the most sales by a wide margin: {money(summ['revenue'].iloc[0])} "
                f"({summ['revenue share %'].iloc[0]:.1f}% of all revenue). The other five are barely visible next to it; the labels give their totals.")

    by = st.segmented_control("Break down by", ["Year", "Month", "Day of week"], default="Year", key="rest_by") or "Year"
    pick = st.multiselect("Restaurants", list(an.STORE_COLORS), default=list(an.STORE_COLORS), key="rest_pick")
    if pick:
        chart(an.fig_store_breakdown(merged, {"Year": "year", "Month": "month", "Day of week": "day"}[by], m, pick))
        st.caption("Each panel has its own y-axis, so compare shapes across panels, not heights.")

    st.subheader("f. Most popular items")
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_top_items(merged, 10))
    top = an.top_items(merged, 10)
    stores_in_top = top["store_name"].value_counts()
    c2.markdown(f"All of the top 10 items by units come from **{', '.join(stores_in_top.index)}**. "
                f"The single most popular item is **{top['item_name'].iloc[0]}** ({top['units'].iloc[0]:,.0f} units).")
    st.markdown("**Most popular item at each restaurant**")
    st.dataframe(an.most_popular_per_store(merged).style.format(
        {"units": "{:,.0f}", "revenue": "${:,.2f}", "share of store units %": "{:.1f}"}), width="stretch")

    st.subheader("g. Highest volume vs most money per day")
    vm = an.volume_vs_money(merged)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_volume_vs_money(merged))
    c2.dataframe(vm.style.format({"units per day": "{:,.1f}", "revenue per day": "${:,.2f}", "avg price per unit": "${:,.2f}"}),
                 width="stretch")
    top_vol, top_rev = vm["units per day"].idxmax(), vm["revenue per day"].idxmax()
    if top_vol == top_rev:
        c2.success(f"Yes. **{top_vol}** sells the most units per day *and* earns the most per day "
                   f"({money(vm.loc[top_vol, 'revenue per day'])}/day).", icon="✅")
    else:
        c2.warning(f"No. **{top_vol}** sells the most units, but **{top_rev}** earns the most per day.", icon="⚠️")
    hi_price = vm["avg price per unit"].idxmax()
    c2.markdown(f"Below the leader, volume and money diverge: **{hi_price}** is #{vm.loc[hi_price, 'volume rank']} by units "
                f"per day but #{vm.loc[hi_price, 'revenue/day rank']} by revenue per day, because its average price per unit "
                f"({money(vm.loc[hi_price, 'avg price per unit'])}) is the highest.")

    st.subheader("h. Most expensive item at each restaurant")
    st.dataframe(an.most_expensive_per_store(items, restaurants).style.format({"price": "${:,.2f}", "kcal": "{:,.0f}"}),
                 width="stretch")


def page_forecast():
    st.title("Forecasting")
    st.markdown(
        "Linear Regression, Random Forest and XGBoost are trained on calendar features. The **last six months "
        "(Jul–Dec 2021) are held out** for testing, models are compared by **RMSE**, and the best one is refitted on all "
        "three years to forecast **2022**."
    )
    c = st.columns([2, 2, 3])
    scope = c[0].selectbox("Scope", ["All restaurants"] + list(an.STORE_COLORS))
    target_label = c[1].selectbox("Target", ["Revenue ($)", "Units sold"])
    trend_adjust = c[2].toggle("Trend-adjust the tree models", value=True,
                               help="Trees cannot predict above the highest value they were trained on, so on a growing "
                                    "business they under-forecast. When on, a growth trend is removed before the tree "
                                    "is trained and added back to its predictions.")
    store = None if scope == "All restaurants" else scope
    target = "revenue" if target_label.startswith("Revenue") else "item_count"
    unit = "$" if target == "revenue" else ""

    series, ev = run_evaluation(target, store, trend_adjust)
    scores = ev.scores.set_index("Model")

    with st.expander("Features used by the models"):
        st.dataframe(pd.DataFrame({"feature": models.FEATURES, "meaning": [models.FEATURE_NOTES[f] for f in models.FEATURES]}),
                     hide_index=True, width="stretch")
        st.markdown("Linear Regression uses one-hot day-of-week and month plus the trend clock and yearly sine/cosine. "
                    "The tree models use all features (without the clock when trend-adjusted). "
                    "**Seasonal naive** (same weekday last year) is shown as a baseline every model should beat.")

    st.subheader("1. Model comparison on the hold-out window")
    k = st.columns(len(models.MODEL_NAMES) + 1)
    for i, name in enumerate(models.MODEL_NAMES + [models.BASELINE]):
        rm = scores.loc[name, "RMSE"]
        delta = None if name == ev.best_model else f"{rm - scores.loc[ev.best_model, 'RMSE']:+,.{0 if unit else 1}f} vs best"
        k[i].metric(("🏆 " if name == ev.best_model else "") + name, f"{unit}{rm:,.{0 if unit else 1}f}", delta,
                    delta_color="inverse")
    c1, c2 = st.columns([2, 3])
    with c1:
        chart(an.fig_model_scores(ev.scores, unit))
    c2.dataframe(ev.scores.style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "MAPE %": "{:.1f}", "Bias %": "{:+.1f}"}),
                 hide_index=True, width="stretch")
    mean_test = ev.predictions["Actual"].mean()
    c2.markdown(f"**{ev.best_model}** wins with RMSE {unit}{scores.loc[ev.best_model, 'RMSE']:,.1f} "
                f"({scores.loc[ev.best_model, 'RMSE'] / mean_test:.0%} of an average test day). "
                f"Bias % shows whether a model over- (+) or under- (−) forecasts the total.")

    shown = st.multiselect("Models on the chart", models.MODEL_NAMES, default=[ev.best_model], key="shown")
    chart(an.fig_test_predictions(ev.predictions, shown, unit))

    st.subheader("2. Next-year forecast")
    model_name = st.selectbox("Forecast model", models.MODEL_NAMES, index=models.MODEL_NAMES.index(ev.best_model),
                              help="Defaults to the model with the lowest test RMSE.")
    fc = run_forecast(target, store, model_name, trend_adjust)
    last_year = series[series.index.year == series.index.max().year]
    k = st.columns(4)
    k[0].metric(f"Forecast total {fc.index.year[0]}", f"{unit}{fc.sum():,.0f}",
                f"{fc.sum() / last_year.sum() - 1:+.1%} vs {last_year.index.year[0]}")
    k[1].metric("Forecast avg per day", f"{unit}{fc.mean():,.{0 if unit else 1}f}")
    by_month = fc.groupby(fc.index.month).sum()
    k[2].metric("Busiest forecast month", pd.Timestamp(fc.index.year[0], int(by_month.idxmax()), 1).strftime("%B"),
                f"{unit}{by_month.max():,.0f}", delta_color="off")
    k[3].metric("Busiest forecast day", f"{fc.idxmax():%a %d %b}", f"{unit}{fc.max():,.0f}", delta_color="off")
    chart(an.fig_forecast(series, fc, unit, model_name))

    monthly = pd.DataFrame({
        "forecast": fc.groupby(fc.index.month).sum(),
        "same month last year": last_year.groupby(last_year.index.month).sum(),
    })
    monthly["change %"] = (monthly["forecast"] / monthly["same month last year"] - 1) * 100
    monthly.index = [pd.Timestamp(2022, i, 1).strftime("%b") for i in monthly.index]
    st.dataframe(monthly.T.style.format("{:,.0f}"), width="stretch")
    if model_name != "Linear Regression" and not trend_adjust:
        st.warning("Tree models without trend adjustment cannot forecast growth: the forecast stays near the last year's level.",
                   icon="⚠️")
    out = fc.rename(f"forecast_{target}").to_frame()
    out.index.name = "date"
    st.download_button("Download daily forecast (CSV)", out.to_csv().encode(),
                       f"forecast_{fc.index.year[0]}_{target}_{(store or 'all').replace(' ', '_').replace(chr(39), '')}.csv",
                       "text/csv")


def page_method():
    st.title("Method and notes")
    st.markdown(
        """
**Data.** `sales.csv` (109,600 rows: 100 items × 1,096 days), `items.csv` (100 items) and `restaurants.csv` (6 restaurants),
merged on `item_id` and `store_id`. Revenue = price × units.

**Target.** Daily totals (revenue or units) for all restaurants or for one restaurant. Days with no sales count as 0.

**Split.** Train: 1 Jan 2019 – 30 Jun 2021. Test: 1 Jul – 31 Dec 2021 (the last six months, as the brief asks).
The split is by time, so no future data leaks into training.

**Models.**
- *Linear Regression*: one-hot weekday and month, linear trend, yearly sine/cosine.
- *Random Forest*: 400 trees, minimum 2 samples per leaf.
- *XGBoost*: 600 rounds, learning rate 0.03, depth 4, row and column subsampling 0.8.
- *Trend adjustment* (on by default for the trees): fit a log-linear growth curve to monthly means, divide it out, train the
  tree on the de-trended target without the clock features, multiply back. Without it, trees cannot forecast growth.
- *Seasonal naive*: same weekday 52 weeks earlier. A baseline, not a candidate.

**Metric.** RMSE on the test window (MAE, MAPE and total bias shown for context).

**Forecast.** The chosen model is refitted on all 36 months and predicts every day of 2022 from calendar features.

**Limits.** Calendar features cannot know about holidays, promotions, price changes or events. The small restaurants
sell a few units a day, so their forecasts are noisy and best read at month level.
"""
    )


nav = st.navigation(
    {
        "Insights": [
            st.Page(page_overview, title="Overview", icon="🏠", url_path="overview", default=True),
            st.Page(page_preliminary, title="Data & outliers", icon="🧹", url_path="data"),
            st.Page(page_patterns, title="Sales patterns", icon="📅", url_path="patterns"),
            st.Page(page_restaurants, title="Restaurants & menu", icon="🍽️", url_path="restaurants"),
        ],
        "Machine learning": [
            st.Page(page_forecast, title="Forecasting", icon="📈", url_path="forecasting"),
            st.Page(page_method, title="Method & notes", icon="📝", url_path="method"),
        ],
    }
)
nav.run()
