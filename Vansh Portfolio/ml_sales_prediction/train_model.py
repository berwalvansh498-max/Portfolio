"""
Future Sales Prediction Model using Multiple Linear Regression (OLS).
Author: Vansh Berwal

Generates a realistic multi-feature sales dataset (if not present),
trains an Ordinary Least Squares Linear Regression model using NumPy/Pandas,
evaluates performance on a held-out test set, forecasts future months,
and exports model artifacts to JSON for the portfolio interactive demo.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "sales_data.csv"
ARTIFACTS_PATH = BASE_DIR / "model_results.json"
WEB_DATA_PATH = BASE_DIR.parent / "assets" / "model_data.js"

FEATURE_COLS = [
    "month_index",
    "tv_ad_spend_k",
    "digital_ad_spend_k",
    "discount_pct",
    "seasonality_index",
]
TARGET_COL = "sales_revenue_k"


def generate_sales_dataset(num_months: int = 60, seed: int = 42) -> pd.DataFrame:
    """Create a realistic 60-month retail & e-commerce sales dataset."""
    rng = np.random.default_rng(seed)
    month_index = np.arange(1, num_months + 1)

    # Seasonal wave peaking in Q4 (months 11-12) and dipping slightly in Q1
    seasonality_index = np.round(
        1.0 + 0.22 * np.sin(2 * np.pi * (month_index - 8) / 12.0), 3
    )

    # Marketing spend grows gradually with seasonal pushes
    tv_ad_spend_k = np.round(
        18.0 + 0.16 * month_index + 4.5 * seasonality_index + rng.normal(0, 2.4, num_months),
        2,
    )
    digital_ad_spend_k = np.round(
        12.0 + 0.28 * month_index + 3.2 * seasonality_index + rng.normal(0, 1.9, num_months),
        2,
    )
    discount_pct = np.round(
        np.clip(8.0 + 4.0 * (seasonality_index - 0.8) + rng.normal(0, 2.1, num_months), 2.0, 25.0),
        2,
    )

    # True underlying linear relationship + realistic market noise
    noise = rng.normal(0, 4.2, num_months)
    sales_revenue_k = np.round(
        34.5
        + 0.72 * month_index
        + 1.85 * tv_ad_spend_k
        + 2.65 * digital_ad_spend_k
        + 1.40 * discount_pct
        + 28.0 * seasonality_index
        + noise,
        2,
    )

    dates = pd.date_range(start="2022-01-01", periods=num_months, freq="MS").strftime("%Y-%m")

    df = pd.DataFrame(
        {
            "date": dates,
            "month_index": month_index,
            "tv_ad_spend_k": tv_ad_spend_k,
            "digital_ad_spend_k": digital_ad_spend_k,
            "discount_pct": discount_pct,
            "seasonality_index": seasonality_index,
            "sales_revenue_k": sales_revenue_k,
        }
    )
    return df


class LinearRegressionOLS:
    """Ordinary Least Squares Multiple Linear Regression implemented with NumPy."""

    def __init__(self) -> None:
        self.intercept_: float = 0.0
        self.coefficients_: np.ndarray = np.array([])
        self.feature_names_: list[str] = []
        self.residual_std_: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "LinearRegressionOLS":
        self.feature_names_ = list(X.columns)
        X_mat = X.to_numpy(dtype=float)
        y_vec = y.to_numpy(dtype=float)

        # Prepend column of 1s for intercept term
        ones = np.ones((X_mat.shape[0], 1), dtype=float)
        X_design = np.hstack([ones, X_mat])

        # Solve normal equation via pseudoinverse for numerical stability
        theta, *_ = np.linalg.lstsq(X_design, y_vec, rcond=None)
        self.intercept_ = float(theta[0])
        self.coefficients_ = theta[1:]

        preds = self.predict(X)
        residuals = y_vec - preds
        dof = max(1, len(y_vec) - X_design.shape[1])
        self.residual_std_ = float(np.sqrt(np.sum(residuals ** 2) / dof))
        return self

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_mat = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=float)
        return self.intercept_ + X_mat @ self.coefficients_


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute R^2, RMSE, MAE, and MAPE."""
    residuals = y_true - y_pred
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    mae = float(np.mean(np.abs(residuals)))
    mape = float(np.mean(np.abs(residuals / np.where(y_true == 0, 1.0, y_true))) * 100.0)
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "mape_pct": round(mape, 2),
    }


def forecast_future_months(
    model: LinearRegressionOLS, df: pd.DataFrame, horizon: int = 6
) -> list[dict[str, float | str | int]]:
    """Forecast the next `horizon` months using projected marketing & seasonality inputs."""
    last_month_idx = int(df["month_index"].iloc[-1])
    last_date = pd.to_datetime(df["date"].iloc[-1] + "-01")
    recent_tv_avg = float(df["tv_ad_spend_k"].tail(6).mean())
    recent_dig_avg = float(df["digital_ad_spend_k"].tail(6).mean())
    recent_disc_avg = float(df["discount_pct"].tail(6).mean())

    future_rows = []
    for step in range(1, horizon + 1):
        m_idx = last_month_idx + step
        date_str = (last_date + pd.DateOffset(months=step)).strftime("%Y-%m")
        seasonality = round(float(1.0 + 0.22 * np.sin(2 * np.pi * (m_idx - 8) / 12.0)), 3)
        tv_spend = round(recent_tv_avg + 0.45 * step + 3.0 * (seasonality - 1.0), 2)
        dig_spend = round(recent_dig_avg + 0.75 * step + 2.5 * (seasonality - 1.0), 2)
        discount = round(min(22.0, max(5.0, recent_disc_avg + 2.0 * (seasonality - 1.0))), 2)

        row_df = pd.DataFrame(
            [
                {
                    "month_index": m_idx,
                    "tv_ad_spend_k": tv_spend,
                    "digital_ad_spend_k": dig_spend,
                    "discount_pct": discount,
                    "seasonality_index": seasonality,
                }
            ]
        )
        pred = float(model.predict(row_df)[0])
        ci_margin = 1.96 * model.residual_std_
        future_rows.append(
            {
                "date": date_str,
                "month_index": m_idx,
                "tv_ad_spend_k": tv_spend,
                "digital_ad_spend_k": dig_spend,
                "discount_pct": discount,
                "seasonality_index": seasonality,
                "predicted_sales_k": round(pred, 2),
                "ci_lower_k": round(pred - ci_margin, 2),
                "ci_upper_k": round(pred + ci_margin, 2),
            }
        )
    return future_rows


def train_and_export(save_csv: bool = True) -> dict:
    """Run full training, chronological 80/20 split evaluation, and export results."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        df = generate_sales_dataset()
        if save_csv:
            df.to_csv(DATA_PATH, index=False)

    # Chronological 80/20 split (48 train months, 12 test months) for time-ordered sales forecasting
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()

    model = LinearRegressionOLS()
    model.fit(train_df[FEATURE_COLS], train_df[TARGET_COL])

    train_preds = model.predict(train_df[FEATURE_COLS])
    test_preds = model.predict(test_df[FEATURE_COLS])
    all_preds = model.predict(df[FEATURE_COLS])

    train_metrics = evaluate_predictions(train_df[TARGET_COL].to_numpy(), train_preds)
    test_metrics = evaluate_predictions(test_df[TARGET_COL].to_numpy(), test_preds)

    # Fit on full dataset for final deployment weights & 6-month forecast
    full_model = LinearRegressionOLS()
    full_model.fit(df[FEATURE_COLS], df[TARGET_COL])
    future_forecast = forecast_future_months(full_model, df, horizon=6)

    historical_records = []
    for idx, row in df.iterrows():
        historical_records.append(
            {
                "date": str(row["date"]),
                "month_index": int(row["month_index"]),
                "tv_ad_spend_k": float(row["tv_ad_spend_k"]),
                "digital_ad_spend_k": float(row["digital_ad_spend_k"]),
                "discount_pct": float(row["discount_pct"]),
                "seasonality_index": float(row["seasonality_index"]),
                "actual_sales_k": float(row["sales_revenue_k"]),
                "predicted_sales_k": round(float(all_preds[idx]), 2),
                "split": "train" if idx < split_idx else "test",
            }
        )

    coefficients = {
        name: round(float(val), 4)
        for name, val in zip(FEATURE_COLS, full_model.coefficients_)
    }

    results = {
        "project": "Future Sales Prediction Model (Linear Regression)",
        "author": "Vansh Berwal",
        "dataset": {
            "total_records": int(len(df)),
            "train_records": int(len(train_df)),
            "test_records": int(len(test_df)),
            "features": FEATURE_COLS,
            "target": TARGET_COL,
            "units": "USD thousands ($k)",
        },
        "model": {
            "algorithm": "Ordinary Least Squares (Multiple Linear Regression)",
            "intercept": round(full_model.intercept_, 4),
            "coefficients": coefficients,
            "residual_std": round(full_model.residual_std_, 4),
        },
        "metrics": {
            "train": train_metrics,
            "test": test_metrics,
        },
        "historical": historical_records,
        "future_forecast": future_forecast,
    }

    ARTIFACTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    WEB_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    WEB_DATA_PATH.write_text(
        "// Auto-generated by ml_sales_prediction/train_model.py\n"
        f"window.SALES_MODEL_DATA = {json.dumps(results, indent=2)};\n",
        encoding="utf-8",
    )
    return results


if __name__ == "__main__":
    summary = train_and_export()
    print("=== Future Sales Prediction Model (Linear Regression) ===")
    print(f"Train R^2: {summary['metrics']['train']['r2']} | Test R^2: {summary['metrics']['test']['r2']}")
    print(f"Test RMSE: ${summary['metrics']['test']['rmse']}k | Test MAE: ${summary['metrics']['test']['mae']}k")
    print(f"Intercept: {summary['model']['intercept']}")
    print("Coefficients:", summary["model"]["coefficients"])
    print("6-Month Forecast Start:", summary["future_forecast"][0])
