"""Regression and backscatter accuracy metrics used by the manuscript."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def _as_1d_float(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def regression_metrics(
    y_true: Iterable[float], y_pred: Iterable[float]
) -> dict[str, float | int]:
    """Return n, R^2, RMSE, MAE, and mean bias (prediction - observation).

    These are the definitions in Eqs. (8)--(10) of the manuscript.  Negative
    R^2 is retained as computed; it is not clipped or hidden.
    """

    observed = _as_1d_float(y_true, "y_true")
    predicted = _as_1d_float(y_pred, "y_pred")
    if observed.shape != predicted.shape:
        raise ValueError(
            f"y_true and y_pred have different lengths: {observed.size} vs {predicted.size}"
        )
    residual = predicted - observed
    sse = float(np.sum(residual**2))
    sst = float(np.sum((observed - observed.mean()) ** 2))
    if sst == 0.0:
        # A constant target is a degenerate case for R^2.  It is clearer to
        # report this explicitly than to emit an arbitrary value.
        if sse == 0.0:
            r2 = float("nan")
        else:
            r2 = float("-inf")
    else:
        r2 = 1.0 - sse / sst
    return {
        "n": int(observed.size),
        "r2": float(r2),
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "bias": float(np.mean(residual)),
    }
