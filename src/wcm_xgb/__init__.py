"""Reference implementation for WCM-calibrated scattering features and XGBoost.

This package is a cleaned, inspectable implementation of the computational
methods described in the manuscript.  It is not a dump of the original
project directory and it contains no field observations or reported results.
"""

from .metrics import regression_metrics
from .wcm import (
    CalibrationSettings,
    WCM_BOUNDS,
    db_to_linear,
    fit_wcm_de,
    linear_to_db,
    radar_vegetation_index,
    wcm_backscatter_db,
    wcm_components,
)

__all__ = [
    "CalibrationSettings",
    "WCM_BOUNDS",
    "db_to_linear",
    "fit_wcm_de",
    "linear_to_db",
    "radar_vegetation_index",
    "regression_metrics",
    "wcm_backscatter_db",
    "wcm_components",
]

__version__ = "1.0.0"
