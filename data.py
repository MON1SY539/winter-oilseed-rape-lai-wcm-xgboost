"""Input validation and deterministic grouping helpers.

Only tabular modeling data are handled here.  The private field observations
are not bundled with this repository.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def read_table(path: str | Path) -> pd.DataFrame:
    """Read a CSV or Excel table without modifying the source file."""

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input table not found: {source}")
    if source.suffix.lower() == ".csv":
        return pd.read_csv(source)
    if source.suffix.lower() in {".xlsx", ".xlsm"}:
        return pd.read_excel(source, engine="openpyxl")
    raise ValueError("Only .csv, .xlsx and .xlsm tabular inputs are supported")


def require_columns(frame: pd.DataFrame, required: Iterable[str], table_name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(
            f"{table_name} is missing required column(s): {', '.join(missing)}. "
            f"Available columns: {', '.join(map(str, frame.columns))}"
        )


def ensure_finite(frame: pd.DataFrame, columns: Iterable[str], table_name: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        bad = ~np.isfinite(values.to_numpy(dtype=np.float64))
        if bad.any():
            examples = frame.index[bad].tolist()[:8]
            raise ValueError(
                f"{table_name}: column '{column}' has {int(bad.sum())} non-numeric or "
                f"non-finite value(s), first row indices {examples}"
            )
        frame[column] = values.astype(np.float64)


def add_lai_class_by_stage(
    frame: pd.DataFrame,
    *,
    stage_col: str = "stage",
    lai_col: str = "lai",
    output_col: str = "lai_class",
    threshold: str = "stage_median",
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Return a copy with low/high LAI labels within each growth stage.

    ``stage_median`` assigns ``low`` when LAI <= the stage-specific median and
    ``high`` otherwise.  The thresholds are returned for reporting.  When
    calibrating separate models this helper is applied only to the training
    partition to avoid using test targets for preprocessing.
    """

    req = [stage_col, lai_col]
    require_columns(frame, req, "modeling table")
    if threshold != "stage_median":
        raise ValueError("Only threshold='stage_median' is implemented")
    result = frame.copy()
    medians: dict[str, float] = {}
    labels = pd.Series(index=result.index, dtype="object")
    for stage, group in result.groupby(stage_col, sort=True, dropna=False):
        if pd.isna(stage):
            raise ValueError("stage contains missing values")
        median = float(group[lai_col].median())
        medians[str(stage)] = median
        labels.loc[group.index] = np.where(group[lai_col] <= median, "low", "high")
    if output_col in result.columns:
        raise ValueError(f"Column '{output_col}' already exists; pass explicit labels instead")
    result[output_col] = labels.astype(str)
    return result, medians


def subset_labels(frame: pd.DataFrame) -> pd.Series:
    """Build ``stage__canopy_class`` labels for WCM calibration."""

    if "subset" in frame.columns:
        subset = frame["subset"].astype(str)
        if subset.str.len().eq(0).any():
            raise ValueError("subset column contains empty labels")
        return subset
    require_columns(frame, ["stage", "canopy_class"], "WCM table")
    stage = frame["stage"].astype(str)
    canopy = frame["canopy_class"].astype(str).str.lower()
    allowed = {"low", "high"}
    unknown = sorted(set(canopy) - allowed)
    if unknown:
        raise ValueError(f"canopy_class must be 'low' or 'high'; found {unknown}")
    return stage + "__" + canopy
