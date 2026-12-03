"""
AEGIS - Cybersecurity Financial Impact Intelligence

Regression evaluation metrics.
"""

import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    explained_variance_score,
)


def evaluate_regression(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)

    y_pred = np.asarray(y_pred, dtype=float)

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction shape mismatch.")

    if not np.isfinite(y_true).all():
        raise ValueError("Invalid target values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Invalid predictions.")

    residuals = y_true - y_pred

    return {

        "MAE": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "RMSE": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "R2": float(
            r2_score(y_true, y_pred)
        ),

        "Median_AE": float(
            median_absolute_error(y_true, y_pred)
        ),

        "Explained_Variance": float(
            explained_variance_score(
                y_true,
                y_pred
            )
        ),

        "Mean_Residual": float(
            np.mean(residuals)
        ),

        "Negative_Predictions": int(
            np.sum(y_pred < 0)
        ),

        "Observations": int(len(y_true)),
    }