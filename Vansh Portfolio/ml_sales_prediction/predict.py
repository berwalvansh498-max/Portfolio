"""
CLI prediction helper for Vansh Berwal's Future Sales Prediction Model.
Loads trained OLS Linear Regression weights from model_results.json and predicts sales.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARTIFACTS_PATH = Path(__file__).resolve().parent / "model_results.json"


def load_artifacts(path: Path = ARTIFACTS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifacts not found at {path}. Run `python3 train_model.py` first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def predict_sales(
    month_index: int,
    tv_ad_spend_k: float,
    digital_ad_spend_k: float,
    discount_pct: float,
    seasonality_index: float,
    artifacts: dict | None = None,
) -> dict[str, float]:
    """Compute predicted future sales ($k) and 95% prediction interval."""
    data = artifacts or load_artifacts()
    model = data["model"]
    coefs = model["coefficients"]
    intercept = float(model["intercept"])
    residual_std = float(model["residual_std"])

    inputs = {
        "month_index": float(month_index),
        "tv_ad_spend_k": float(tv_ad_spend_k),
        "digital_ad_spend_k": float(digital_ad_spend_k),
        "discount_pct": float(discount_pct),
        "seasonality_index": float(seasonality_index),
    }

    contributions = {
        feat: round(coefs[feat] * val, 3) for feat, val in inputs.items()
    }
    prediction = intercept + sum(contributions.values())
    margin = 1.96 * residual_std

    return {
        "predicted_sales_k": round(prediction, 2),
        "ci_lower_k": round(prediction - margin, 2),
        "ci_upper_k": round(prediction + margin, 2),
        "intercept": round(intercept, 3),
        **{f"contrib_{k}": v for k, v in contributions.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict future monthly sales revenue ($k) using Linear Regression."
    )
    parser.add_argument("--month-index", type=int, default=61, help="Month sequence index (e.g. 61)")
    parser.add_argument("--tv", type=float, default=32.0, help="TV ad spend ($k)")
    parser.add_argument("--digital", type=float, default=31.0, help="Digital ad spend ($k)")
    parser.add_argument("--discount", type=float, default=10.0, help="Average discount percentage")
    parser.add_argument("--seasonality", type=float, default=1.05, help="Seasonality index (0.78-1.22)")
    args = parser.parse_args()

    result = predict_sales(
        month_index=args.month_index,
        tv_ad_spend_k=args.tv,
        digital_ad_spend_k=args.digital,
        discount_pct=args.discount,
        seasonality_index=args.seasonality,
    )
    print(f"Predicted Sales: ${result['predicted_sales_k']}k")
    print(f"95% Range:       ${result['ci_lower_k']}k - ${result['ci_upper_k']}k")


if __name__ == "__main__":
    main()
