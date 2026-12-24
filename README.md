# Restaurant Sales Forecasting

An interactive Streamlit app for the Fresh Analytics capstone. It explores three years of daily restaurant sales (2019–2021) and forecasts 2022 demand with Linear Regression, Random Forest and XGBoost.

## What it answers

| Brief | Where in the app |
|---|---|
| Preliminary a–c: import, shape and structure, outliers, merge into one dataset | **Data & outliers** |
| EDA a–d: overall pattern, day of week, month of year, quarters | **Sales patterns** |
| EDA e–h: restaurant comparison, popular items, volume vs revenue per day, most expensive items | **Restaurants & menu** |
| Forecasting: features, 6-month hold-out, RMSE comparison, next-year forecast | **Forecasting** |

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

**Forecasting** (all restaurants, daily revenue, test period Jul–Dec 2021)

| Model | Test RMSE |
|---|---|
| XGBoost (trend-adjusted) | **$626** |
| Random Forest (trend-adjusted) | $636 |
| Linear Regression | $720 |
| Same weekday last year (baseline) | $968 |

The 2022 forecast from XGBoost totals about $2.65M, 10.6% more than 2021.

Tree models can't predict values above anything they saw in training, so on a growing business they under-forecast. The app removes a fitted growth trend before training the tree models and adds it back to their predictions. This is the "trend adjustment" switch on the Forecasting page. Without it, the order flips: Linear Regression $720, Random Forest $732, XGBoost $805.

## Project layout

```
app.py                  Streamlit UI (six pages via st.navigation)
data.py                 load, check and merge the data; `python data.py` rebuilds the merged file
analysis.py             EDA tables and Plotly charts (no Streamlit code)
models.py               features, models, hold-out evaluation, forecast (no Streamlit code)
data/raw/               sales.csv, items.csv, restaurants.csv as delivered
data/merged/            merged_sales.csv, the single dataset every chart and model reads
tests/test_app.py       smoke test: every page renders, the models beat the baseline
.streamlit/config.toml  theme
```

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python data.py                    # optional: rebuild data/merged/merged_sales.csv
streamlit run app.py
```

To run the smoke test: `python tests/test_app.py`

## Deploy to Streamlit Community Cloud

1. Sign in at share.streamlit.io with GitHub and click **Create app**.
2. Choose this repository, branch `main`, and main file `app.py`.
3. Under **Advanced settings**, choose **Python 3.12**.
4. Click **Deploy**.

All data is in the repo, so no secrets are needed. The models train when the app starts and stay cached, which takes a few seconds the first time.

## Version pins

`scikit-learn==1.7.2` and `xgboost==2.1.4` are pinned on purpose. On the development PC, Windows Smart App Control blocks the newer Windows builds of these libraries, but these versions load there. They also install normally on Streamlit Cloud.
