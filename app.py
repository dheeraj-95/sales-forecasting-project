"""Fresh Analytics: restaurant sales insights and next-year demand forecast (Streamlit)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import streamlit as st

from fresh import analysis as an
from fresh import data, models

st.set_page_config(page_title="Fresh Analytics · Sales Forecasting", page_icon="📈", layout="wide")


# ------------------------------------------------------------------ cached data
@st.cache_data(show_spinner="Loading sales data…")
def load():
    sales, items, restaurants = data.load_raw()   # raw files: only for the data-quality checks
    merged = data.load_merged()                    # data/merged/merged_sales.csv: used by every analysis and model
    return sales, items, restaurants, merged, data.daily_totals(merged)


@st.cache_data(show_spinner="Training and scoring models on the last 6 months…")
def run_evaluation(target: str, store: str | None, trend_adjust: bool):
    series = models.daily_series(load()[3], target, store)
    return series, models.evaluate(series, trend_adjust)


@st.cache_data(show_spinner="Refitting on all history and forecasting next year…")
def run_forecast(target: str, store: str | None, model_name: str, trend_adjust: bool) -> pd.Series:
    return models.forecast(models.daily_series(load()[3], target, store), model_name, trend_adjust)


@st.cache_data(show_spinner="Measuring feature importance…")
def run_importance(target: str, store: str | None, model_name: str, trend_adjust: bool):
    return models.feature_importance(models.daily_series(load()[3], target, store), model_name, trend_adjust)


@st.cache_data(show_spinner="Reading the model's calendar effects…")
def run_effects(target: str, store: str | None):
    return models.calendar_effects(models.daily_series(load()[3], target, store))


def money(v: float) -> str:
    return f"${v:,.0f}"


def chart(fig, **kw):
    if fig is not None:
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False}, **kw)


sales, items, restaurants, merged, daily_all = load()
FIRST, LAST = merged["date"].min().date(), merged["date"].max().date()
STORES = list(an.STORE_COLORS)

# Widgets that are not drawn on a page lose their state; re-assigning keeps the sidebar
# filters (and forecast settings) when the user moves between pages.
DEFAULTS = {"f_dates": (FIRST, LAST), "f_stores": STORES, "f_menu": data.MENU_TYPES, "f_measure": "Revenue",
            "fc_scope": "All restaurants", "fc_target": "Revenue ($)", "fc_trend": True}
for _k, _v in DEFAULTS.items():
    st.session_state.setdefault(_k, _v)
for _k in list(DEFAULTS) + ["fc_model"]:
    if _k in st.session_state:
        st.session_state[_k] = st.session_state[_k]


def _apply_preset():
    p = st.session_state.get("f_preset")
    if p == "All":
        st.session_state["f_dates"] = (FIRST, LAST)
    elif p:
        st.session_state["f_dates"] = (dt.date(int(p), 1, 1), dt.date(int(p), 12, 31))


# ------------------------------------------------------------------ sidebar filters (insight pages)
def insight_filters():
    """Sidebar filters shared by the insight pages. Returns the filtered rows, daily totals and the measure."""
    sb = st.sidebar
    sb.header("Filters")
    sb.segmented_control("Quick range", ["All", "2019", "2020", "2021"], key="f_preset", on_change=_apply_preset,
                         help="Sets the date range below to one year, or back to all three.")
    picked = sb.date_input("Date range", min_value=FIRST, max_value=LAST, key="f_dates", format="DD/MM/YYYY")
    start, end = (picked if isinstance(picked, (list, tuple)) and len(picked) == 2 else (FIRST, LAST))
    stores = sb.multiselect("Restaurants", STORES, key="f_stores")
    menu = sb.multiselect("Menu type", data.MENU_TYPES, key="f_menu",
                          help="Grouped from item names: drinks (smoothies, cocktails, juices, soft drinks), "
                               "desserts (cakes) and mains (everything else).")
    measure_label = sb.radio("Measure", ["Revenue", "Units sold"], horizontal=True, key="f_measure")
    measure = "item_count" if measure_label == "Units sold" else "revenue"

    df = merged[(merged["date"].dt.date >= start) & (merged["date"].dt.date <= end)
                & merged["store_name"].isin(stores) & merged["menu_type"].isin(menu)]
    days = (end - start).days + 1
    sb.caption(f"Showing {len(df):,} rows · {days:,} days · {len(stores)} of {len(STORES)} restaurants")
    if df.empty or not stores or not menu:
        st.warning("No data matches the filters. Widen the date range or select at least one restaurant and menu type.")
        st.stop()
    daily = (df.groupby("date")[["revenue", "item_count"]].sum()
               .reindex(pd.date_range(start, end, freq="D"), fill_value=0).rename_axis("date").reset_index())
    filtered = (start, end) != (FIRST, LAST) or len(stores) < len(STORES) or len(menu) < len(data.MENU_TYPES)
    return df, daily, measure, filtered


def filter_note(filtered: bool):
    if filtered:
        st.caption("Filters from the sidebar are applied to every number and chart on this page.")


# ------------------------------------------------------------------ pages
def page_overview():
    df, daily, m, filtered = insight_filters()
    st.title("Restaurant sales at a glance")
    st.caption(f"Fresh Analytics · {df['store_name'].nunique()} restaurants · {df['item_id'].nunique()} menu items · "
               f"{daily['date'].min():%d %b %Y} – {daily['date'].max():%d %b %Y}")
    filter_note(filtered)

    yt = an.yearly_table(daily)
    summ = an.store_summary(df)
    c = st.columns(5)
    c[0].metric("Revenue", money(df["revenue"].sum()))
    c[1].metric("Units sold", f"{df['item_count'].sum():,.0f}")
    if len(yt) >= 2 and pd.notna(yt["revenue growth %"].iloc[-1]):
        c[2].metric(f"{yt.index[-1]} vs {yt.index[-2]}", money(yt["revenue"].iloc[-1]), f"{yt['revenue growth %'].iloc[-1]:+.1f}%")
    else:
        c[2].metric("Revenue per day", money(daily["revenue"].mean()))
    c[3].metric("Top restaurant", summ.index[0], f"{summ['revenue share %'].iloc[0]:.1f}% of revenue", delta_color="off")
    c[4].metric("Avg units per day", f"{daily['item_count'].mean():,.0f}")

    wd = an.by_weekday(daily, m)
    mon = an.monthly_by_year(daily, m).mean(axis=1)
    mt = an.menu_type_table(df)
    findings = []
    if len(yt) >= 2:
        growth = ", ".join(f"{g:+.1f}% in {y}" for y, g in yt["revenue growth %"].dropna().items())
        findings.append(f"**Growth.** Revenue changed {growth}.")
    findings.append(f"**Busiest day: {wd.idxmax()}.** It averages {an._num(wd.max(), '$' if m == 'revenue' else '')} a day; "
                    f"{wd.idxmin()} is the quietest at {an._num(wd.min(), '$' if m == 'revenue' else '')}.")
    if len(mon.dropna()) >= 6:
        findings.append(f"**Season.** {mon.idxmax()} is the strongest month and {mon.idxmin()} the weakest.")
    findings.append(f"**Leading restaurant.** {summ.index[0]} brings in {summ['revenue share %'].iloc[0]:.1f}% of revenue.")
    if len(mt) > 1:
        findings.append(f"**Menu.** {mt['revenue share %'].idxmax()} make {mt['revenue share %'].max():.0f}% of revenue "
                        f"from {int(mt.loc[mt['revenue share %'].idxmax(), 'items'])} items.")
    st.subheader("Key findings")
    st.markdown("\n".join(f"- {f}" for f in findings))

    chart(an.fig_overall(daily, m))
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_monthly_totals(daily, m))
    with c2:
        chart(an.fig_menu_types(df, m))


def page_data():
    st.title("Data quality and preparation")
    st.caption("This page describes the full dataset, so the sidebar filters do not apply here.")
    if not data.raw_available():
        st.caption("The repository ships only the merged dataset. It contains every column of the three source files, "
                   "so the source tables below are rebuilt from it exactly.")

    st.subheader("Three source files")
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

    st.subheader("Outliers")
    flagged = daily_all[daily_all["revenue_outlier"]]
    seasonal = daily_all[daily_all["seasonal_outlier"]]
    col1, col2 = st.columns(2)
    with col1:
        chart(an.fig_daily_box(daily_all))
    with col2:
        chart(an.fig_item_count_box(merged))
    st.markdown(
        f"""
- A plain IQR rule flags **{len(flagged)}** of {len(daily_all):,} days on total revenue.
- Compared with days of the same weekday and month, **{len(seasonal)}** day(s) are more than 3 standard deviations away.
  Busy days are seasonal peaks (summer weekends), not data errors.
- Item-level counts are very skewed: Bob's Diner sells hundreds of units of some items a day while other restaurants sell single units.
  That is the business mix, not noise.

**Decision:** no rows are removed or capped. The models see the real peaks, and RMSE (which punishes large misses) is the right metric for them.
"""
    )
    if len(seasonal):
        st.dataframe(seasonal[["date", "revenue", "item_count", "seasonal_z"]].round(2), hide_index=True)

    st.subheader("Merged dataset")
    st.markdown(
        "The three files are joined into **one dataset, `data/merged/merged_sales.csv`**, which every chart and model in "
        "this app reads from: sales ⟶ items on `item_id`, items ⟶ restaurants on `store_id`, plus revenue = price × item_count. "
        "With the source files in `data/raw/`, `python -m fresh.data` rebuilds it."
    )
    fresh = data.merge_datasets(sales, items, restaurants)[data.MERGED_COLUMNS]
    same = len(fresh) == len(merged) and fresh.reset_index(drop=True).equals(merged[data.MERGED_COLUMNS].reset_index(drop=True))
    c = st.columns(3)
    c[0].metric("Rows", f"{len(merged):,}", f"{len(merged) - len(sales):+,} vs sales.csv", delta_color="off")
    c[1].metric("Columns", len(data.MERGED_COLUMNS))
    c[2].metric("Unmatched item or store ids", int(merged[["item_name", "store_name"]].isna().any(axis=1).sum()))
    if not same:
        st.warning("The saved merged file differs from a fresh merge of the raw files. Run `python -m fresh.data` to rebuild it.", icon="⚠️")
    st.dataframe(merged[data.MERGED_COLUMNS].head(200), hide_index=True, width="stretch",
                 column_config={"date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    st.download_button("Download merged dataset (CSV)", merged[data.MERGED_COLUMNS].to_csv(index=False).encode(),
                       "merged_sales.csv", "text/csv")


def page_patterns():
    df, daily, m, filtered = insight_filters()
    label = "revenue" if m == "revenue" else "units"
    st.title("When people buy")
    filter_note(filtered)

    st.subheader("Trend over time")
    chart(an.fig_overall(daily, m))
    yt = an.yearly_table(daily)
    c1, c2 = st.columns([2, 3])
    c1.dataframe(yt.astype(float).style.format({"revenue": "${:,.0f}", "units": "{:,.0f}", "revenue growth %": "{:+.1f}"}, na_rep="–"),
                 width="stretch")
    if len(yt) >= 2:
        c2.markdown(f"Sales follow a **repeating yearly wave** on a **rising trend**. Annual revenue went from "
                    f"{money(yt['revenue'].iloc[0])} ({yt.index[0]}) to {money(yt['revenue'].iloc[-1])} ({yt.index[-1]}). "
                    f"The thin daily line also shows a strong weekly rhythm.")
    else:
        c2.markdown("Select more than one year in the sidebar to compare years.")

    st.subheader("Day of week")
    wd = an.by_weekday(daily, m)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_weekday(daily, m))
    top2 = wd.nlargest(2)
    uplift = top2.mean() / wd.drop(top2.index).mean() - 1 if wd.drop(top2.index).mean() else float("nan")
    rising = bool((wd.loc["Monday":"Friday"].diff().dropna() > 0).all())
    c2.markdown(
        f"- Highest: **{wd.idxmax()}**, lowest: **{wd.idxmin()}**.\n"
        f"- {top2.index[0]} and {top2.index[1]} average **{uplift:+.0%}** {label} vs the other five days.\n"
        + (f"- Daily {label} rises every day from Monday to Friday, then falls sharply on Sunday. "
           "Staffing and prep should follow the same curve." if rising else "")
    )

    st.subheader("Weekday and month together")
    chart(an.fig_heatmap(daily, m))
    st.caption("Each cell is the average for that weekday in that month. The weekly and yearly patterns stack: "
               "summer Fridays and Saturdays are the busiest days of the year.")

    st.subheader("Month of year")
    p = an.monthly_by_year(daily, m)
    chart(an.fig_monthly(daily, m))
    avg = p.mean(axis=1).dropna()
    years = list(p.columns)
    beats = [f"{b} beat {a} in {(p[b] > p[a]).sum()} of {p[[a, b]].dropna().shape[0]} months" for a, b in zip(years, years[1:])]
    if len(avg) >= 2:
        st.markdown(f"On average **{avg.idxmax()}** is the strongest month and **{avg.idxmin()}** the weakest "
                    f"({avg.max() / avg.min():.1f}× apart)." + (f" Growth is broad-based: {' and '.join(beats)}." if beats else ""))
    yoy = an.fig_yoy(daily, m)
    if yoy is not None:
        chart(yoy)

    st.subheader("Quarters")
    q = an.quarterly_avg(daily, m)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_quarterly(daily, m))
    c2.dataframe(q.style.format({"mean": "{:,.0f}", "min": "{:,.0f}", "max": "{:,.0f}", "share %": "{:.1f}"}),
                 width="stretch")
    summer = q["share %"].reindex(["Q2", "Q3"]).sum()
    c2.markdown(f"**{q['share %'].idxmax()}** is the strongest quarter ({q['share %'].max():.0f}% of a typical year) and "
                f"**{q['share %'].idxmin()}** the weakest ({q['share %'].min():.0f}%). Q2 and Q3 together carry {summer:.0f}%.")


def page_restaurants():
    df, daily, m, filtered = insight_filters()
    st.title("Restaurants and menu")
    filter_note(filtered)

    st.subheader("How the restaurants compare")
    summ = an.store_summary(df)
    c1, c2 = st.columns([2, 3])
    with c1:
        chart(an.fig_store_totals(df, m))
    c2.dataframe(summ.style.format({"revenue": "${:,.0f}", "units": "{:,.0f}", "revenue per day": "${:,.2f}",
                                    "units per day": "{:,.1f}", "revenue share %": "{:.2f}", "avg price per unit": "${:,.2f}"}),
                 width="stretch")
    if len(summ) > 1:
        st.markdown(f"**{summ.index[0]}** leads with {money(summ['revenue'].iloc[0])} "
                    f"({summ['revenue share %'].iloc[0]:.1f}% of revenue for the selection).")

    by = st.segmented_control("Break down by", ["Year", "Month", "Day of week"], default="Year", key="rest_by") or "Year"
    stores = [s for s in STORES if s in set(df["store_name"])]
    chart(an.fig_store_breakdown(df, {"Year": "year", "Month": "month", "Day of week": "day"}[by], m, stores))
    st.caption("Each panel has its own y-axis, so compare shapes across panels, not heights.")

    st.subheader("Menu mix")
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_menu_mix(df, m))
    mt = an.menu_type_table(df)
    c2.dataframe(mt.style.format({"revenue": "${:,.0f}", "units": "{:,.0f}", "revenue share %": "{:.1f}",
                                  "avg price per unit": "${:,.2f}"}), width="stretch")
    if len(mt) > 1:
        c2.markdown(f"**{mt['revenue share %'].idxmax()}** bring in the most revenue; **{mt['units'].idxmax()}** sell "
                    f"the most units.")

    st.subheader("Most popular items")
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_top_items(df, 10))
    top = an.top_items(df, 10)
    stores_in_top = top["store_name"].value_counts()
    c2.markdown(f"The top {len(top)} items by units come from **{', '.join(stores_in_top.index)}**. "
                f"The single most popular item is **{top['item_name'].iloc[0]}** ({top['units'].iloc[0]:,.0f} units).")
    c2.markdown("**Most popular item at each restaurant**")
    c2.dataframe(an.most_popular_per_store(df).style.format(
        {"units": "{:,.0f}", "revenue": "${:,.2f}", "share of store units %": "{:.1f}"}), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        chart(an.fig_item_map(df))
    with c2:
        chart(an.fig_pareto(df, m))
        cum = an.pareto(df, m)
        if len(cum):
            n80 = int((cum < 80).sum() + 1)
            st.caption(f"{n80} of {len(cum)} items with sales make 80% of {'revenue' if m == 'revenue' else 'units'}.")

    st.subheader("Sales volume vs money made per day")
    vm = an.volume_vs_money(df)
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_volume_vs_money(df))
    c2.dataframe(vm.style.format({"units per day": "{:,.1f}", "revenue per day": "${:,.2f}", "avg price per unit": "${:,.2f}"}),
                 width="stretch")
    top_vol, top_rev = vm["units per day"].idxmax(), vm["revenue per day"].idxmax()
    if len(vm) > 1:
        if top_vol == top_rev:
            c2.success(f"**{top_vol}** sells the most units per day *and* earns the most per day "
                       f"({money(vm.loc[top_vol, 'revenue per day'])}/day).", icon="✅")
        else:
            c2.warning(f"**{top_vol}** sells the most units, but **{top_rev}** earns the most per day.", icon="⚠️")
        hi_price = vm["avg price per unit"].idxmax()
        c2.markdown(f"Below the leader, volume and money diverge: **{hi_price}** is #{vm.loc[hi_price, 'volume rank']} by units "
                    f"per day but #{vm.loc[hi_price, 'revenue/day rank']} by revenue per day, because its average price per unit "
                    f"({money(vm.loc[hi_price, 'avg price per unit'])}) is the highest.")

    st.subheader("Most expensive item at each restaurant")
    it = an.item_table(df)
    priciest = (it.loc[it.groupby("store_name")["price"].idxmax(), ["store_name", "item_name", "price", "kcal"]]
                  .sort_values("price", ascending=False).set_index("store_name"))
    c1, c2 = st.columns([3, 2])
    with c1:
        chart(an.fig_price_kcal(it))
    c2.dataframe(priciest.style.format({"price": "${:,.2f}", "kcal": "{:,.0f}"}), width="stretch")
    corr = it[["price", "kcal"]].corr().iloc[0, 1] if len(it) > 2 else float("nan")
    if pd.notna(corr):
        c2.caption(f"Price and calories are {'barely' if abs(corr) < 0.3 else 'moderately' if abs(corr) < 0.6 else 'strongly'} "
                   f"related across items (correlation {corr:.2f}).")


def page_forecast():
    sb = st.sidebar
    sb.header("Forecast settings")
    scope = sb.selectbox("Restaurant", ["All restaurants"] + STORES, key="fc_scope")
    target_label = sb.radio("Forecast", ["Revenue ($)", "Units sold"], key="fc_target", horizontal=True)
    trend_adjust = sb.toggle("Trend-adjust the tree models", key="fc_trend",
                             help="Trees cannot predict above the highest value they were trained on, so on a growing "
                                  "business they forecast a flat future. When on, a growth trend is removed before the "
                                  "tree is trained and added back to its predictions.")
    store = None if scope == "All restaurants" else scope
    target = "revenue" if target_label.startswith("Revenue") else "item_count"
    unit = "$" if target == "revenue" else ""
    series, ev = run_evaluation(target, store, trend_adjust)
    scores = ev.scores.set_index("Model")
    if st.session_state.get("fc_model") not in models.MODEL_NAMES:
        st.session_state["fc_model"] = ev.best_model
    model_name = sb.selectbox("Model used for the forecast", models.MODEL_NAMES, key="fc_model",
                              help="Starts on the model with the lowest test RMSE.")
    sb.caption(f"Best on the hold-out period: **{ev.best_model}**")

    st.title("Demand forecast")
    st.markdown(
        f"Linear Regression, Random Forest and XGBoost learn daily {'revenue' if unit else 'units'} for "
        f"**{scope.lower() if store is None else scope}** from calendar features. They are tested on the last six months "
        f"({ev.test_start:%b} – {series.index.max():%b %Y}), compared by RMSE, and refitted on all history to forecast "
        f"**{series.index.max().year + 1}**."
    )

    st.subheader("How the models compare")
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

    st.subheader("Hold-out period: actual vs predicted")
    shown = st.multiselect("Models on the chart", models.MODEL_NAMES, default=[ev.best_model], key="shown")
    chart(an.fig_test_predictions(ev.predictions, shown, unit))

    st.subheader(f"{series.index.max().year + 1} forecast")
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
    if model_name != "Linear Regression" and not trend_adjust:
        st.warning("Tree models without trend adjustment cannot forecast growth: the forecast stays near the last year's level.",
                   icon="⚠️")

    if model_name == "Linear Regression":
        chart(an.fig_monthly_forecast(fc, last_year, unit))
        chart(an.fig_calendar_effects(run_effects(target, store)))
        st.caption("The model multiplies these weekday-in-month effects by a growth trend: 100 is an average day, "
                   "so 150 means 50% busier. Choose Random Forest or XGBoost in the sidebar to see their feature importance.")
    else:
        c1, c2 = st.columns([3, 2])
        with c1:
            chart(an.fig_monthly_forecast(fc, last_year, unit))
        with c2:
            chart(an.fig_feature_importance(run_importance(target, store, model_name, trend_adjust).nlargest(8), model_name))

    monthly = pd.DataFrame({
        "forecast": fc.groupby(fc.index.month).sum(),
        "same month last year": last_year.groupby(last_year.index.month).sum(),
    })
    monthly["change %"] = (monthly["forecast"] / monthly["same month last year"] - 1) * 100
    monthly.index = [pd.Timestamp(2022, i, 1).strftime("%b") for i in monthly.index]
    st.dataframe(monthly.T.style.format("{:,.0f}"), width="stretch")
    out = fc.rename(f"forecast_{target}").to_frame()
    out.index.name = "date"
    st.download_button("Download daily forecast (CSV)", out.to_csv().encode(),
                       f"forecast_{fc.index.year[0]}_{target}_{(store or 'all').replace(' ', '_').replace(chr(39), '')}.csv",
                       "text/csv")

    with st.expander("Features the models use"):
        st.dataframe(pd.DataFrame({"feature": models.FEATURES, "meaning": [models.FEATURE_NOTES[f] for f in models.FEATURES]}),
                     hide_index=True, width="stretch")
        st.markdown("Linear Regression predicts log(1 + sales) from one-hot weekday × month, the trend clock and the yearly "
                    "sine/cosine. The tree models use all features (without the clock when trend-adjusted). "
                    "**Seasonal naive** (same weekday last year) is shown as a baseline every model should beat.")


def page_method():
    st.title("Method and notes")
    st.markdown(
        """
**Data.** `sales.csv` (109,600 rows: 100 items × 1,096 days), `items.csv` (100 items) and `restaurants.csv` (6 restaurants),
merged on `item_id` and `store_id`. Revenue = price × units. Menu type (mains, desserts, drinks) is grouped from item names.

**Target.** Daily totals (revenue or units) for all restaurants or for one restaurant. Days with no sales count as 0.

**Split.** Train: 1 Jan 2019 – 30 Jun 2021. Test: 1 Jul – 31 Dec 2021, the last six months.
The split is by time, so no future data leaks into training.

**Models.**
- *Linear Regression*: a multiplicative calendar model. It predicts log(1 + daily sales) from one-hot weekday × month
  (84 cells, so the weekly shape can change through the year), a linear trend and a yearly sine/cosine. In log space
  every effect is a percentage, so the weekly and seasonal swings grow with the business, and the trend is steady
  percentage growth. This cut its test RMSE from $720 (additive weekday + month) to $606.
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
            st.Page(page_patterns, title="Sales patterns", icon="📅", url_path="patterns"),
            st.Page(page_restaurants, title="Restaurants & menu", icon="🍽️", url_path="restaurants"),
            st.Page(page_data, title="Data quality", icon="🧹", url_path="data"),
        ],
        "Forecasting": [
            st.Page(page_forecast, title="Demand forecast", icon="📈", url_path="forecasting"),
            st.Page(page_method, title="Method & notes", icon="📝", url_path="method"),
        ],
    }
)
nav.run()
