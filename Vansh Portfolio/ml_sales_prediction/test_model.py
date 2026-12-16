"""Unit tests for the Linear Regression Future Sales Prediction model."""

from __future__ import annotations

import unittest
import numpy as np
import pandas as pd

from train_model import (
    FEATURE_COLS,
    LinearRegressionOLS,
    evaluate_predictions,
    train_and_export,
)
from predict import predict_sales


class TestSalesLinearRegression(unittest.TestCase):
    def test_exact_linear_recovery(self) -> None:
        X = pd.DataFrame(
            {
                "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
                "x2": [2.0, 1.0, 4.0, 3.0, 5.0],
            }
        )
        # y = 10 + 3*x1 + 2*x2
        y = pd.Series(10.0 + 3.0 * X["x1"] + 2.0 * X["x2"])

        model = LinearRegressionOLS().fit(X, y)
        self.assertAlmostEqual(model.intercept_, 10.0, places=5)
        self.assertAlmostEqual(float(model.coefficients_[0]), 3.0, places=5)
        self.assertAlmostEqual(float(model.coefficients_[1]), 2.0, places=5)

    def test_train_and_export_quality(self) -> None:
        results = train_and_export(save_csv=True)
        self.assertEqual(results["dataset"]["total_records"], 60)
        self.assertEqual(results["dataset"]["features"], FEATURE_COLS)
        self.assertGreater(results["metrics"]["test"]["r2"], 0.85)
        self.assertEqual(len(results["future_forecast"]), 6)

    def test_predict_sales_monotonic_with_digital_spend(self) -> None:
        results = train_and_export(save_csv=True)
        low = predict_sales(61, 30.0, 20.0, 10.0, 1.0, artifacts=results)
        high = predict_sales(61, 30.0, 40.0, 10.0, 1.0, artifacts=results)
        self.assertGreater(high["predicted_sales_k"], low["predicted_sales_k"])
        self.assertLess(low["ci_lower_k"], low["predicted_sales_k"])
        self.assertGreater(low["ci_upper_k"], low["predicted_sales_k"])

    def test_evaluate_metrics_perfect_fit(self) -> None:
        y = np.array([100.0, 120.0, 140.0])
        metrics = evaluate_predictions(y, y)
        self.assertEqual(metrics["r2"], 1.0)
        self.assertEqual(metrics["rmse"], 0.0)
        self.assertEqual(metrics["mae"], 0.0)


if __name__ == "__main__":
    unittest.main()
