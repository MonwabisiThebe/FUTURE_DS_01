# Retail Revenue Forecasting & Discount Policy

An end-to-end data science project on four years of retail transactions (Sample Superstore, 2014–2017, 9,994 order lines). It answers two business questions:

1. **How much revenue will each category bring in over the next three months?** Answered with direct multi-horizon forecasting, validated in a leakage-free rolling backtest.
2. **What is discounting costing the business, and what should the discount policy be?** Answered by recomputing profit under alternative discount caps, with best- and worst-case bounds.

> Started as a sales performance analysis during my Future Interns Data Science & Analytics internship (April–May 2026) and extended afterwards into forecasting, policy simulation and a tested Python package.

## Results at a glance

| Question | Result |
| --- | --- |
| Category revenue forecast (1–3 months ahead) | Blend of gradient boosting and seasonal naive: **28.9% WAPE**, against 31.3% for the seasonal-naive baseline |
| Company revenue forecast | Gradient boosting: **21.7% WAPE**, against 25.1% for the baseline |
| Why order lines lose money | A line loses money **exactly when its discount exceeds its list margin**; this holds for 100% of the 1,871 loss-making lines |
| Value of a 20% discount cap | **+\$111k to +\$219k** profit over 2014–2017 (on a \$286k base), positive **even if every affected order is lost** |
| Worst sub-categories | Tables (64% of lines sold at a loss), Bookcases (48%), Binders (40%), Machines (38%) |

![Discount cap impact](reports/figures/discount_cap_impact.png)

## Interactive dashboard

`streamlit_app.py` turns the project into a tool with three pages:

- **Sales overview:** revenue, profit, margin and loss share, filterable by year, region and category.
- **Revenue forecast:** backtest accuracy per model, forecast vs actual for each category and horizon, and the January–March 2018 forecast.
- **Discount simulator:** choose a discount cap and an assumed share of lost orders, and see the profit impact live, together with the per-sub-category guardrails. The worst-case curve peaks at a 20% cap: below that, the cap starts cutting into profitable orders.

```bash
streamlit run streamlit_app.py
```

## 1. Revenue forecasting

- **Target:** monthly revenue per category (Furniture, Office Supplies, Technology), forecast 1, 2 and 3 months ahead.
- **Features**, all built only from data available at the forecast date: revenue in the same month last year, 3- and 12-month trailing averages, trailing year-on-year growth, calendar month (cyclical encoding), horizon and category.
- **Validation:** rolling-origin backtest over 23 forecast dates (January 2016 to November 2017). At each date the models are retrained on the past only. A unit test rebuilds the features from truncated data to prove there is no look-ahead leakage.
- **Models:** seasonal naive, seasonal naive with growth, ridge regression, gradient boosting (scikit-learn `HistGradientBoostingRegressor`), and a blend of gradient boosting with seasonal naive.

| Model | WAPE per category | WAPE company total |
| --- | --- | --- |
| Blend (boosting + seasonal naive) | **28.9%** | 23.1% |
| Gradient boosting | 31.0% | **21.7%** |
| Seasonal naive (baseline) | 31.3% | 25.1% |
| Seasonal naive + growth | 33.6% | 23.5% |
| Ridge regression | 34.3% | 26.9% |

The seasonal-naive baseline is hard to beat on its own with only 48 months of data. Combining it with gradient boosting gives the best category forecasts, and gradient boosting is best for company totals. The notebook includes a January–March 2018 forecast.

![Backtest WAPE](reports/figures/forecast_backtest_wape.png)

## 2. Discount policy

Sales are recorded after discount, so list price, cost and list margin can be recovered for every order line. This allows profit to be recomputed exactly under any discount cap, holding quantity and cost fixed.

- **Discount guardrails:** a break-even discount (median list margin) and a recommended cap for each of the 17 sub-categories. See `reports/discount_guardrails.csv`.
- **A 20% flat cap affects 13.9% of order lines (1,020 orders):**
  - Same volume: profit goes from \$286k to **\$506k**.
  - Worst case, where every affected order is lost entirely: profit still rises to **\$398k**, because those orders currently lose \$111k combined.
- **Recommendation:** introduce the cap with manager approval for exceptions, and pilot it in the Central region (highest discounts, lowest margin) before rolling it out.

![Break-even vs actual discount](reports/figures/discount_guardrails.png)

## Repository structure

```
FUTURE_DS_01/
├── data/Sample - Superstore.csv
├── src/superstore/
│   ├── data.py            # loading, cleaning, monthly series
│   ├── forecasting.py     # leakage-free features, models, rolling backtest, WAPE
│   └── pricing.py         # list margin, discount caps, volume bounds, guardrails
├── notebooks/
│   ├── 01_sales_performance.ipynb   # descriptive analysis (internship work, revised)
│   ├── 02_revenue_forecasting.ipynb
│   └── 03_discount_policy.ipynb
├── streamlit_app.py                 # interactive dashboard
├── scripts/run_pipeline.py          # one command: backtest, final forecast, policy outputs
├── tests/                           # data, leakage, metric, pricing and dashboard tests
├── reports/                         # metrics.json, forecasts, guardrails, figures
├── requirements.txt                 # runtime (also used by Streamlit Community Cloud)
└── requirements-dev.txt             # + pytest, jupyter
```

## How to run

```bash
pip install -r requirements-dev.txt
python -m pytest tests            # 12 tests (3 dashboard tests need Streamlit)
python scripts/run_pipeline.py    # writes reports/ and models/
streamlit run streamlit_app.py    # dashboard
jupyter notebook notebooks/       # run the notebooks in order
```

## Limitations

- Four years of monthly data is a short history, and promotions, prices and stock levels are not in the dataset.
- The discount simulation does not model how demand responds to price; the best- and worst-case scenarios bound that uncertainty instead.
- Sample Superstore is a public training dataset, so the results show the method rather than describing a real company.

## Tools

Python · Pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Streamlit · pytest · Jupyter

## Author

**Monwabisi Thebe** · BSc Computer Science & Mathematics, University of Fort Hare
[GitHub](https://github.com/MonwabisiThebe) · [LinkedIn](https://www.linkedin.com/in/monwabisi-thebe)
