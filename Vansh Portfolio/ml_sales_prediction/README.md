# Future Sales Prediction Model (Linear Regression)

**Author:** Vansh Berwal

An end-to-end Multiple Linear Regression (Ordinary Least Squares) pipeline that forecasts future monthly sales revenue (`sales_revenue_k`) from historical marketing spend, promotional discounting, time trend, and seasonality signals.

## Features
- `month_index` — Sequential time trend index
- `tv_ad_spend_k` — Monthly TV advertising budget ($k)
- `digital_ad_spend_k` — Monthly digital marketing spend ($k)
- `discount_pct` — Average promotional discount (%)
- `seasonality_index` — Cyclical retail seasonality factor

## Quick Start

```bash
# 1. Train the OLS model, run chronological 80/20 evaluation, and generate artifacts
python3 train_model.py

# 2. Run unit tests
python3 -m unittest discover -s . -v

# 3. Predict future sales from the CLI
python3 predict.py --month-index 61 --tv 32 --digital 31 --discount 10 --seasonality 1.05
```

Running `train_model.py` updates both `model_results.json` and `../assets/model_data.js`, keeping the portfolio web interface synchronized with the Python model weights.
