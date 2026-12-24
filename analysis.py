"""EDA tables and Plotly figures. Pure functions, no Streamlit."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from data import DAY_ORDER, MONTH_ORDER

# ------------------------------------------------------------------ visual system
INK, INK_2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9c9c9c"

# Colour follows the restaurant (by store id), never its rank, so filters never repaint.
STORE_COLORS = {
    "Bob's Diner": SERIES[0], "Beachfront Bar": SERIES[1], "Sweet Shack": SERIES[2],
    "Fou Cher": SERIES[3], "Corner Cafe": SERIES[4], "Surfs Up": SERIES[5],
}
MODEL_COLORS = {
    "Linear Regression": SERIES[0], "Random Forest": SERIES[1], "XGBoost": SERIES[2], "Seasonal naive": NEUTRAL,
}
YEAR_COLORS = {2019: "#9dc8f7", 2020: "#519ced", 2021: "#1757ac"}  # ordinal: one hue, light → dark

pio.templates["fresh"] = go.layout.Template(
    layout=dict(
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", size=13, color=INK),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, colorway=SERIES,
        margin=dict(l=8, r=24, t=56, b=8),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
        xaxis=dict(automargin=True, showgrid=False, linecolor=AXIS, ticks="outside", tickcolor=AXIS,
                   tickfont=dict(color=INK_2), title=dict(font=dict(color=INK_2))),
        yaxis=dict(automargin=True, gridcolor=GRID, zeroline=False, linecolor=AXIS, tickfont=dict(color=INK_2),
                   title=dict(font=dict(color=INK_2))),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1,
                    font=dict(color=INK_2), title=None),
        hoverlabel=dict(bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK)),
        hovermode="x unified", barcornerradius=4, bargap=0.25,
    )
)
pio.templates.default = "fresh"

MEASURES = {"revenue": ("Revenue", "$"), "item_count": ("Units sold", "")}


def _fmt(measure: str) -> str:
    return "$,.0f" if measure == "revenue" else ",.0f"


def _num(v: float, unit: str = "", decimals: int = 0) -> str:
    return f"{unit}{v:,.{decimals}f}"


def _label(measure: str) -> str:
    return MEASURES[measure][0]


# ------------------------------------------------------------------ preliminary
def fig_daily_box(daily: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Box(x=daily["revenue"], name="", marker_color=SERIES[0], boxpoints="outliers",
                           line=dict(width=1.5), hovertemplate="$%{x:,.0f}<extra></extra>"))
    fig.update_layout(title="Daily revenue distribution (all restaurants)", height=220, hovermode="closest",
                      xaxis=dict(tickformat="$,.0f", title=None), showlegend=False)
    return fig


def fig_item_count_box(df: pd.DataFrame) -> go.Figure:
    sold = df[df["item_count"] > 0]
    fig = go.Figure()
    for store, color in STORE_COLORS.items():
        sub = sold[sold["store_name"] == store]
        fig.add_trace(go.Box(x=sub["item_count"], name=store, marker_color=color, boxpoints="outliers",
                             line=dict(width=1.5), hovertemplate="%{x} units<extra>" + store + "</extra>"))
    fig.update_layout(title="Units per item per day, days with a sale (log scale)", height=340, showlegend=False,
                      hovermode="closest", xaxis=dict(type="log", title="units"))
    return fig


# ------------------------------------------------------------------ a. overall pattern
def fig_overall(daily: pd.DataFrame, measure: str = "revenue") -> go.Figure:
    s = daily.set_index("date")[measure]
    roll = s.rolling(28, center=True, min_periods=14).mean()
    fig = go.Figure([
        go.Scatter(x=s.index, y=s, name="Daily", mode="lines", line=dict(color="#b6d5f8", width=1),
                   hovertemplate="%{y:" + _fmt(measure) + "}"),
        go.Scatter(x=roll.index, y=roll, name="28-day average", mode="lines", line=dict(color=SERIES[0], width=2.5),
                   hovertemplate="%{y:" + _fmt(measure) + "}"),
    ])
    fig.update_layout(title=f"Daily {_label(measure).lower()}, 2019–2021", height=380,
                      yaxis=dict(tickformat=_fmt(measure), title=None), xaxis=dict(title=None))
    return fig


def yearly_table(daily: pd.DataFrame) -> pd.DataFrame:
    y = daily.groupby(daily["date"].dt.year).agg(revenue=("revenue", "sum"), units=("item_count", "sum"))
    y["revenue growth %"] = y["revenue"].pct_change() * 100
    y.index.name = "year"
    return y


# ------------------------------------------------------------------ b. day of week
def by_weekday(daily: pd.DataFrame, measure: str = "revenue") -> pd.Series:
    d = daily.assign(day=pd.Categorical(daily["date"].dt.day_name(), DAY_ORDER, ordered=True))
    return d.groupby("day", observed=True)[measure].mean()


def fig_weekday(daily: pd.DataFrame, measure: str = "revenue") -> go.Figure:
    s = by_weekday(daily, measure)
    fig = go.Figure(go.Bar(x=s.index.astype(str), y=s, marker_color=SERIES[0],
                           hovertemplate="%{x}: %{y:" + _fmt(measure) + "}<extra></extra>"))
    fig.update_layout(title=f"Average daily {_label(measure).lower()} by day of week", height=340,
                      hovermode="closest", yaxis=dict(tickformat=_fmt(measure), title=None))
    return fig


# ------------------------------------------------------------------ c. months
def monthly_by_year(daily: pd.DataFrame, measure: str = "revenue") -> pd.DataFrame:
    d = daily.assign(year=daily["date"].dt.year,
                     month=pd.Categorical(daily["date"].dt.strftime("%b"), MONTH_ORDER, ordered=True))
    return d.pivot_table(index="month", columns="year", values=measure, aggfunc="sum", observed=True)


def fig_monthly(daily: pd.DataFrame, measure: str = "revenue") -> go.Figure:
    p = monthly_by_year(daily, measure)
    fig = go.Figure()
    for year in p.columns:
        fig.add_trace(go.Scatter(x=p.index.astype(str), y=p[year], name=str(year), mode="lines+markers",
                                 line=dict(color=YEAR_COLORS.get(year, SERIES[0]), width=2),
                                 marker=dict(size=8, line=dict(color=SURFACE, width=2)),
                                 hovertemplate="%{y:" + _fmt(measure) + "}"))
    fig.update_layout(title=f"Monthly {_label(measure).lower()} by year", height=380,
                      yaxis=dict(tickformat=_fmt(measure), title=None))
    return fig


# ------------------------------------------------------------------ d. quarters
def quarterly_avg(daily: pd.DataFrame, measure: str = "revenue") -> pd.DataFrame:
    q = daily.groupby([daily["date"].dt.year.rename("year"), daily["date"].dt.quarter.rename("quarter")])[measure].sum()
    out = q.groupby("quarter").agg(["mean", "min", "max"])
    out["share %"] = out["mean"] / out["mean"].sum() * 100
    out.index = [f"Q{i}" for i in out.index]
    return out


def fig_quarterly(daily: pd.DataFrame, measure: str = "revenue") -> go.Figure:
    q = quarterly_avg(daily, measure)
    fig = go.Figure(go.Bar(
        x=q.index, y=q["mean"], marker_color=SERIES[0],
        error_y=dict(type="data", symmetric=False, array=q["max"] - q["mean"], arrayminus=q["mean"] - q["min"],
                     color=INK_2, thickness=1.2, width=6),
        customdata=q[["min", "max", "share %"]].to_numpy(),
        hovertemplate="%{x}: average %{y:" + _fmt(measure) + "}<br>range %{customdata[0]:" + _fmt(measure)
                      + "} – %{customdata[1]:" + _fmt(measure) + "}<br>%{customdata[2]:.1f}% of the year<extra></extra>",
    ))
    fig.update_layout(title=f"Quarterly {_label(measure).lower()}, averaged over 2019–2021 (whiskers: min–max year)",
                      height=360, hovermode="closest", yaxis=dict(tickformat=_fmt(measure), title=None))
    return fig


# ------------------------------------------------------------------ e. restaurants
def store_summary(df: pd.DataFrame) -> pd.DataFrame:
    days = df["date"].nunique()
    g = df.groupby("store_name").agg(revenue=("revenue", "sum"), units=("item_count", "sum"),
                                     menu_items=("item_id", "nunique"))
    g["revenue per day"] = g["revenue"] / days
    g["units per day"] = g["units"] / days
    g["revenue share %"] = g["revenue"] / g["revenue"].sum() * 100
    g["avg price per unit"] = g["revenue"] / g["units"]
    return g.sort_values("revenue", ascending=False)


def fig_store_totals(df: pd.DataFrame, measure: str = "revenue") -> go.Figure:
    s = df.groupby("store_name")[measure].sum().sort_values()
    fig = go.Figure(go.Bar(y=s.index, x=s, orientation="h", marker_color=[STORE_COLORS[n] for n in s.index],
                           text=[_num(v, "$" if measure == "revenue" else "") for v in s],
                           textposition="outside", textfont=dict(color=INK), cliponaxis=False,
                           hovertemplate="%{y}: %{x:" + _fmt(measure) + "}<extra></extra>"))
    fig.update_layout(title=f"Total {_label(measure).lower()} by restaurant, 2019–2021", height=320, margin=dict(r=90),
                      hovermode="closest", xaxis=dict(title=None, showgrid=True, gridcolor=GRID, tickformat=_fmt(measure)),
                      yaxis=dict(showgrid=False, title=None))
    return fig


def fig_store_breakdown(df: pd.DataFrame, by: str, measure: str = "revenue", stores: list[str] | None = None) -> go.Figure:
    """Small multiples, one panel per restaurant with its own y-axis: Bob's Diner is ~99 % of
    revenue, so a shared axis would flatten every other restaurant to zero."""
    stores = stores or list(STORE_COLORS)
    key = {"year": "year", "month": "month_name", "day": "day_name"}[by]
    agg = "sum" if by in ("year", "month") else "mean"
    if by == "day":
        per_day = df.groupby(["store_name", "date", "day_name"], observed=True)[measure].sum().reset_index()
        t = per_day.groupby(["store_name", "day_name"], observed=True)[measure].mean().unstack(0)
        title = f"Average daily {_label(measure).lower()} by day of week"
    else:
        t = df.groupby([key, "store_name"], observed=True)[measure].agg(agg).unstack(1)
        title = f"{_label(measure)} by {'year' if by == 'year' else 'month (2019–2021 combined)'}"
    cols = 3
    rows = -(-len(stores) // cols)
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=stores, horizontal_spacing=0.07, vertical_spacing=0.16)
    for i, store in enumerate(stores):
        r, c = divmod(i, cols)
        series = t[store] if store in t else pd.Series(dtype=float)
        fig.add_trace(go.Bar(x=[str(x) for x in series.index], y=series, marker_color=STORE_COLORS[store], name=store,
                             showlegend=False, hovertemplate="%{x}: %{y:" + _fmt(measure) + "}<extra>" + store + "</extra>"),
                      row=r + 1, col=c + 1)
    fig.update_yaxes(tickformat="$~s" if measure == "revenue" else "~s", gridcolor=GRID)
    fig.update_xaxes(tickfont=dict(size=10))
    fig.update_annotations(font=dict(size=13, color=INK))
    fig.update_layout(title=title, height=300 * rows, hovermode="closest", bargap=0.2)
    return fig


# ------------------------------------------------------------------ f. popular items
def top_items(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    t = (df.groupby(["item_name", "store_name"], as_index=False)
           .agg(units=("item_count", "sum"), revenue=("revenue", "sum"), price=("price", "first"), kcal=("kcal", "first"))
           .sort_values("units", ascending=False).head(n).reset_index(drop=True))
    t.index += 1
    return t


def fig_top_items(df: pd.DataFrame, n: int = 10) -> go.Figure:
    t = top_items(df, n).iloc[::-1]
    fig = go.Figure(go.Bar(y=t["item_name"] + "  ·  " + t["store_name"], x=t["units"], orientation="h",
                           marker_color=[STORE_COLORS[s] for s in t["store_name"]],
                           hovertemplate="%{y}<br>%{x:,.0f} units<extra></extra>"))
    fig.update_layout(title=f"Top {n} items by units sold (bar colour = restaurant)", height=40 * n + 80,
                      hovermode="closest", xaxis=dict(tickformat=",.0f", title=None, showgrid=True, gridcolor=GRID),
                      yaxis=dict(showgrid=False, title=None))
    return fig


def most_popular_per_store(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["store_name", "item_name"], as_index=False).agg(units=("item_count", "sum"), revenue=("revenue", "sum"))
    g["share of store units %"] = g["units"] / g.groupby("store_name")["units"].transform("sum") * 100
    best = g.loc[g.groupby("store_name")["units"].idxmax()].sort_values("units", ascending=False)
    return best.set_index("store_name")


# ------------------------------------------------------------------ g. volume vs money per day
def volume_vs_money(df: pd.DataFrame) -> pd.DataFrame:
    s = store_summary(df)[["units per day", "revenue per day", "avg price per unit"]]
    s["volume rank"] = s["units per day"].rank(ascending=False).astype(int)
    s["revenue/day rank"] = s["revenue per day"].rank(ascending=False).astype(int)
    return s.sort_values("volume rank")


def fig_volume_vs_money(df: pd.DataFrame) -> go.Figure:
    s = volume_vs_money(df)
    fig = go.Figure()
    positions = {"Bob's Diner": "bottom left", "Corner Cafe": "bottom center", "Surfs Up": "top right",
                 "Fou Cher": "top center", "Beachfront Bar": "top left", "Sweet Shack": "bottom right"}
    for store, row in s.iterrows():
        fig.add_trace(go.Scatter(x=[row["units per day"]], y=[row["revenue per day"]], mode="markers+text", name=store,
                                 text=[store], textposition=positions.get(store, "top center"), cliponaxis=False, textfont=dict(color=INK, size=12),
                                 marker=dict(size=14, color=STORE_COLORS[store], line=dict(color=SURFACE, width=2)),
                                 hovertemplate=store + "<br>%{x:,.1f} units/day<br>%{y:$,.0f}/day<extra></extra>"))
    fig.update_layout(title="Units per day vs revenue per day (log–log)", height=400, hovermode="closest",
                      showlegend=False, xaxis=dict(type="log", title="units per day", showgrid=True, gridcolor=GRID),
                      yaxis=dict(type="log", title="revenue per day", tickprefix="$"))
    return fig


# ------------------------------------------------------------------ h. most expensive item
def most_expensive_per_store(items: pd.DataFrame, restaurants: pd.DataFrame) -> pd.DataFrame:
    it = items.merge(restaurants.rename(columns={"id": "store_id", "name": "store_name"}), on="store_id")
    best = it.loc[it.groupby("store_name")["cost"].idxmax()].sort_values("cost", ascending=False)
    return best.rename(columns={"name": "item_name", "cost": "price"}).set_index("store_name")[["item_name", "price", "kcal"]]


# ------------------------------------------------------------------ forecasting figures
def fig_model_scores(scores: pd.DataFrame, unit: str) -> go.Figure:
    s = scores.sort_values("RMSE", ascending=False)
    fmt = "$,.0f" if unit == "$" else ",.1f"
    fig = go.Figure(go.Bar(y=s["Model"], x=s["RMSE"], orientation="h",
                           marker_color=[MODEL_COLORS.get(m, NEUTRAL) for m in s["Model"]],
                           text=[_num(v, unit, 0 if unit == "$" else 1) for v in s["RMSE"]],
                           textposition="outside", textfont=dict(color=INK),
                           hovertemplate="%{y}: RMSE %{x:" + fmt + "}<extra></extra>"))
    fig.update_layout(title="Test RMSE, last 6 months (lower is better)", height=280, hovermode="closest",
                      xaxis=dict(tickformat=fmt, title=None, showgrid=True, gridcolor=GRID,
                                 range=[0, s["RMSE"].max() * 1.18]),
                      yaxis=dict(showgrid=False, title=None))
    return fig


def fig_test_predictions(preds: pd.DataFrame, models_shown: list[str], unit: str) -> go.Figure:
    fmt = "$,.0f" if unit == "$" else ",.1f"
    fig = go.Figure(go.Scatter(x=preds.index, y=preds["Actual"], name="Actual", mode="lines",
                               line=dict(color=INK, width=1.5), hovertemplate="%{y:" + fmt + "}"))
    for m in models_shown:
        fig.add_trace(go.Scatter(x=preds.index, y=preds[m], name=m, mode="lines",
                                 line=dict(color=MODEL_COLORS[m], width=2), hovertemplate="%{y:" + fmt + "}"))
    fig.update_layout(title="Hold-out window: actual vs predicted", height=400, yaxis=dict(tickformat=fmt, title=None))
    return fig


def fig_forecast(history: pd.Series, fc: pd.Series, unit: str, model_name: str) -> go.Figure:
    fmt = "$,.0f" if unit == "$" else ",.1f"
    h28 = history.rolling(28, center=True, min_periods=14).mean()
    f28 = fc.rolling(28, center=True, min_periods=14).mean()
    color = MODEL_COLORS.get(model_name, SERIES[2])
    fig = go.Figure([
        go.Scatter(x=history.index, y=history, name="History (daily)", mode="lines", line=dict(color="#d6d6d6", width=1),
                   hovertemplate="%{y:" + fmt + "}"),
        go.Scatter(x=h28.index, y=h28, name="History (28-day avg)", mode="lines", line=dict(color=INK_2, width=2),
                   hovertemplate="%{y:" + fmt + "}"),
        go.Scatter(x=fc.index, y=fc, name="Forecast (daily)", mode="lines", line=dict(color=color, width=1), opacity=0.45,
                   hovertemplate="%{y:" + fmt + "}"),
        go.Scatter(x=f28.index, y=f28, name="Forecast (28-day avg)", mode="lines", line=dict(color=color, width=2.5),
                   hovertemplate="%{y:" + fmt + "}"),
    ])
    fig.add_vline(x=fc.index.min(), line=dict(color=AXIS, width=1))
    fig.update_layout(title=f"Next-year forecast with {model_name}", height=420, yaxis=dict(tickformat=fmt, title=None))
    return fig
