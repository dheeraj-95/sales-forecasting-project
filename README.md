# Restaurant Sales Forecasting

An interactive Streamlit app for the Fresh Analytics capstone. It explores three years of daily restaurant sales (2019–2021) and forecasts 2022 demand with Linear Regression, Random Forest and XGBoost.

**Live app:** https://sales-forecasting-capstone.streamlit.app/

![Overview page](docs/images/01_overview.png)

## What's in the app

| Page | What it shows |
|---|---|
| **Overview** | Headline numbers, key findings, the daily trend, month-by-month totals and sales by menu type |
| **Sales patterns** | Trend over time, day of week, a weekday × month heatmap, month of year, growth vs the same month last year, quarters |
| **Restaurants & menu** | Restaurant comparison, breakdowns by year, month and weekday, menu mix, most popular items, a price vs popularity map of every item, how concentrated sales are, volume vs money per day, most expensive items with calories |
| **Data quality** | Structure of the source tables, quality checks, outliers, and the merged dataset |
| **Demand forecast** | Model comparison on the last six months, actual vs predicted, the 2022 forecast, a monthly outlook and what drives each model |
| **Method & notes** | How the data, features, models and evaluation work |

**Sidebar filters** (Overview, Sales patterns, Restaurants & menu): a quick year range or any date range, restaurants, menu type (mains, desserts, drinks) and the measure (revenue or units). Every number, chart and finding on those pages follows the filters.

**Forecast settings** (Demand forecast page): which restaurant, revenue or units, trend adjustment for the tree models, and which model makes the forecast.

## Results

**Data**
- 109,600 sales rows (100 items × 1,096 days), with no nulls, duplicates or price mismatches.
- 79% of rows are zero sales. That's because the file is a full item × day grid, not because data is missing.
- No outliers were removed. The busiest days are seasonal peaks (summer, Friday and Saturday), not data errors.

**Sales patterns**
- Revenue grew 14.0% in 2020 and 12.4% in 2021.
- Sales rise from Monday to a Friday–Saturday peak, and Sunday is the lowest day of the week.
- The year peaks in July and bottoms out in January. Q2 and Q3 each bring in about 30% of a typical year's revenue.

**Restaurants and menu**
- Bob's Diner earns 99% of all revenue and sells all ten of the most popular items.
- It is also the restaurant that earns the most per day.
- Fou Cher sells the fewest units a day but ranks second for revenue per day, because its items are the most expensive.
- Mains bring in 77% of revenue. Drinks sell the most units.

**Forecasting** (all restaurants, daily revenue, test period Jul–Dec 2021)

| Model | Test RMSE |
|---|---|
| **Linear Regression** (weekday × month, log target) | **$606** |
| XGBoost (trend-adjusted) | $626 |
| Random Forest (trend-adjusted) | $636 |
| Linear Regression, first version (additive weekday + month) | $720 |
| Same weekday last year (baseline) | $968 |

The 2022 forecast from Linear Regression totals about **$2.71M**, 12.8% more than 2021, in line with the 12–14% growth of past years.

**How Linear Regression went from $720 to $606.** The first version was additive: a Friday added the same dollars in January as in July, and the weekly swing stayed the same size while the business grew. The improved model has two changes:
- one effect per weekday in each month (84 combinations), so the weekly shape can change through the year;
- a log target, so every effect is a percentage and the swings grow with the business.

Neither change helps on its own ($807 and $739). Together they bring the error down by 16%.

**Why the tree models need trend adjustment.** Tree models can't predict above anything they saw in training, so on a growing business they forecast a flat future: plain Random Forest gives +0.2% for 2022, plain XGBoost +1.4%. The app removes a fitted growth trend before training them and adds it back to their predictions. Without it, their test errors are $732 and $805.

## Screenshots

**Demand forecast:** model comparison on the hold-out window, actual vs predicted, the 2022 forecast and what the model learned

![Demand forecast page](docs/images/05_forecasting.png)

**Sales patterns:** trend, day of week, weekday × month heatmap, month of year, year-on-year growth, quarters

![Sales patterns page](docs/images/03_sales_patterns.png)

**Restaurants & menu:** restaurant comparison, menu mix, popular items, item map, sales concentration, volume vs money, most expensive items

![Restaurants and menu page](docs/images/04_restaurants_menu.png)

**Data quality:** structure, quality checks, outliers and the merged dataset

![Data quality page](docs/images/02_data_outliers.png)

## Notebooks (for submission)

Run them in order. Each one is self-contained, and they are saved with their outputs.

| Notebook | Covers |
|---|---|
| [notebooks/01_preliminary_analysis.ipynb](notebooks/01_preliminary_analysis.ipynb) | Import, shape and structure, quality checks, outliers, merge. Writes `data/merged/merged_sales.csv` |
| [notebooks/02_exploratory_data_analysis.ipynb](notebooks/02_exploratory_data_analysis.ipynb) | EDA questions a–h, with charts and findings |
| [notebooks/03_sales_forecasting.ipynb](notebooks/03_sales_forecasting.ipynb) | Features, 6-month hold-out, Linear Regression, Random Forest and XGBoost by RMSE, improving Linear Regression, 2022 forecast. Writes `outputs/` |

To run them yourself: `pip install -r requirements-dev.txt`, then open them in Jupyter or VS Code. Notebook 1 needs the three original files in `data/raw/` (see below). Notebooks 2 and 3 only need the merged file.

## Data

The repository ships only **`data/merged/merged_sales.csv`**: one row per date and item, with date, item_id, price, item_count, item_name, kcal, store_id, store_name and revenue. It holds every column of the three original files, so the app rebuilds the source tables from it exactly for its data-quality page.

To rebuild the merged file from the originals, put `sales.csv`, `items.csv` and `restaurants.csv` in `data/raw/` (git ignores that folder) and run `python -m fresh.data`.

## Project layout

```
app.py                  Streamlit UI (six pages via st.navigation, sidebar filters)
fresh/data.py           load, check and merge the data; menu types; `python -m fresh.data` rebuilds the merged file
fresh/analysis.py       EDA tables and Plotly charts (no Streamlit code)
fresh/models.py         features, models, hold-out evaluation, forecast (no Streamlit code)
data/merged/            merged_sales.csv, the single dataset every chart and model reads
notebooks/              the three submission notebooks, saved with outputs
outputs/                forecast_2022_daily_revenue.csv and model_comparison.csv (from notebook 3)
docs/images/            app screenshots
tests/test_app.py       smoke test: every page renders, filters work, the models beat the baseline
.streamlit/config.toml  theme
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
streamlit run app.py
```

To run the smoke test: `python tests/test_app.py`

## Deploy to Streamlit Community Cloud

The app is deployed at https://sales-forecasting-capstone.streamlit.app/ from the `main` branch. To deploy your own copy:

1. Sign in at share.streamlit.io with GitHub and click **Create app**.
2. Choose this repository, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Click **Deploy**.

All data is in the repo, so no secrets are needed. The models train when the app starts and stay cached, which takes a few seconds the first time.

## Version pins

`scikit-learn==1.7.2` and `xgboost==2.1.4` are pinned on purpose. On the development PC, Windows Smart App Control blocks the newer Windows builds of these libraries, but these versions load there. They also install normally on Streamlit Cloud.
