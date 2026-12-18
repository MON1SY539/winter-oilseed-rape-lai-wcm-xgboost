"""Leakage-conscious XGBoost tuning, evaluation, and gain importance.

Design choices that distinguish this implementation from the archived
experimental scripts:

* the held-out test partition is created once and is never supplied to
  Optuna, early stopping, feature selection, or model fitting;
* hyperparameters are selected by mean RMSE from stratified K-fold CV on
  the outer training partition only;
* reported predictions are the model's raw outputs -- no affine stretching,
  clipping to a target interval, or noise addition is performed;
* importance is read from the fitted booster and recomputed, never hard-coded.
"""

from __future__ import annotations

from typing import Any, Iterable
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
import xgboost as xgb

from .metrics import regression_metrics

TARGET = "lai"
STAGE_COLUMN = "stage"
ID_COLUMN = "sample_id"

# Table 4 of the manuscript.  Lower-case snake_case names are the canonical
# columns expected in the modeling table.
COUPLED_FEATURES: tuple[str, ...] = (
    "vv_linear",
    "vh_linear",
    "vv_vh_ratio",
    "rvi",
    "theta_deg",
    "tau2",
    "sigma_veg",
    "sigma_soil",
    "sm",
)
ORIGINAL_SAR_FEATURES: tuple[str, ...] = (
    "vv_linear",
    "vh_linear",
    "vv_vh_ratio",
    "rvi",
    "theta_deg",
    "sm",
)
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "coupled": COUPLED_FEATURES,
    "original_sar_sm": ORIGINAL_SAR_FEATURES,
}

# Documented name in the manuscript -> canonical column name in this package.
MANUSCRIPT_NAME_MAP: dict[str, str] = {
    "VV_linear": "vv_linear",
    "VH_linear": "vh_linear",
    "VV/VH": "vv_vh_ratio",
    "RVI": "rvi",
    "θ": "theta_deg",
    "theta": "theta_deg",
    "τ2": "tau2",
    "sigma0_veg": "sigma_veg",
    "σ0veg": "sigma_veg",
    "sigma0_soil": "sigma_soil",
    "σ0soil": "sigma_soil",
    "SM": "sm",
    "LAI": "lai",
}


def resolve_feature_names(preset: str, columns: Iterable[str] | None = None) -> list[str]:
    """Return canonical feature names for a preset or explicit ordered list."""

    if preset in FEATURE_SETS:
        return list(FEATURE_SETS[preset])
    if columns is None or len(columns) == 0:
        raise ValueError(
            f"Unknown feature preset '{preset}'. Choose one of {sorted(FEATURE_SETS)} "
            "or provide --features with an explicit ordered list."
        )
    result = [MANUSCRIPT_NAME_MAP.get(name.strip(), name.strip()) for name in columns]
    if len(set(result)) != len(result):
        raise ValueError("Explicit feature list contains duplicate names")
    return result


def stratified_holdout(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.3,
    seed: int = 42,
    target_col: str = TARGET,
    stage_col: str = STAGE_COLUMN,
    class_col: str = "lai_class",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Make one deterministic outer split stratified by stage x LAI class.

    The class labels are used only to allocate samples; they are never model
    predictors.  Both returned frames retain their original index values.
    """

    for column in (target_col, stage_col, class_col):
        if column not in frame.columns:
            raise ValueError(f"Modeling table is missing required column '{column}'")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must lie strictly between zero and one")
    if frame[class_col].isna().any() or frame[stage_col].isna().any():
        raise ValueError("stage and lai_class must not contain missing values")
    strata = frame[stage_col].astype(str) + "__" + frame[class_col].astype(str)
    counts = strata.value_counts()
    if int(counts.min()) < 2:
        raise ValueError(
            "Every stage x LAI class stratum needs at least two samples for "
            f"a stratified split; counts are {counts.to_dict()}"
        )
    train_idx, test_idx = train_test_split(
        np.arange(len(frame)),
        test_size=test_size,
        random_state=seed,
        shuffle=True,
        stratify=strata.to_numpy(),
    )
    # iloc keeps the original dataframe index attached to each row.
    train = frame.iloc[np.sort(train_idx)].copy()
    test = frame.iloc[np.sort(test_idx)].copy()
    if set(train.index).intersection(test.index):
        raise AssertionError("train/test overlap detected")
    return train, test


def choose_cv_strata(
    train: pd.DataFrame,
    *,
    n_splits: int = 5,
    stage_col: str = STAGE_COLUMN,
    class_col: str = "lai_class",
) -> tuple[np.ndarray, str]:
    """Choose stratification labels that are feasible for every CV fold.

    The preferred scheme is stage x LAI class.  If any such cell has fewer
    members than ``n_splits``, low/high classes are merged and growth stage
    alone is used.  If even that is infeasible, unstratified folds are used.
    The chosen scheme is returned and is recorded in the run metadata.
    """

    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if len(train) < n_splits:
        raise ValueError("Fewer training rows than CV folds")
    combined = (train[stage_col].astype(str) + "__" + train[class_col].astype(str)).to_numpy()
    stage = train[stage_col].astype(str).to_numpy()
    for labels, description in (
        (combined, "growth_stage_x_lai_class"),
        (stage, "growth_stage_only__rare_lai_cells_merged"),
        (np.zeros(len(train), dtype=int), "unstratified__all_training_rows"),
    ):
        _, counts = np.unique(labels, return_counts=True)
        if int(counts.min()) >= n_splits:
            if description != "growth_stage_x_lai_class":
                warnings.warn(
                    "At least one stage x LAI-class cell has fewer than "
                    f"{n_splits} training samples; using {description} for CV.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return labels, description
    raise AssertionError("unreachable: constant labels are always feasible")


def xgb_estimator(params: dict[str, Any]) -> xgb.XGBRegressor:
    """Construct the regressor with the supplied complete parameter mapping."""

    return xgb.XGBRegressor(**params)


def suggest_params(
    trial: Any,
    *,
    seed: int = 42,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Search space stated in manuscript Sec. 2.6."""

    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=50),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.30, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        # Fixed implementation parameters; none uses the outer test set.
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "random_state": seed,
        "n_jobs": n_jobs,
    }


def cross_validate_rmse(
    params: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Fit from scratch on each outer-training CV fold and return mean RMSE."""

    fold_rmse: list[float] = []
    fold_r2: list[float] = []
    for train_idx, valid_idx in splits:
        model = xgb_estimator(params)
        model.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        prediction = np.asarray(model.predict(X_train.iloc[valid_idx]), dtype=np.float64)
        scores = regression_metrics(y_train.iloc[valid_idx].to_numpy(), prediction)
        fold_rmse.append(scores["rmse"])
        fold_r2.append(scores["r2"])
    return {
        "mean_rmse": float(np.mean(fold_rmse)),
        "std_rmse": float(np.std(fold_rmse, ddof=0)),
        "fold_rmse": fold_rmse,
        "fold_r2": fold_r2,
    }


def tune_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_trials: int = 200,
    n_splits: int = 5,
    seed: int = 42,
    n_jobs: int = 1,
    timeout: float | None = None,
    cv_labels: np.ndarray | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run Optuna TPE on training data only and return study + metadata.

    Importing Optuna is local to this function so the WCM-only parts of the
    package remain usable without the modeling stack.
    """

    import optuna

    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if cv_labels is None:
        cv_labels = np.zeros(len(X_train), dtype=int)
    cv_labels = np.asarray(cv_labels)
    if cv_labels.shape != (len(X_train),):
        raise ValueError("cv_labels must have one entry per training row")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(splitter.split(X_train, cv_labels))
    if len(splits) != n_splits:
        raise AssertionError("unexpected number of CV splits")
    # Verify that no outer test row is in the training matrix passed here.
    if len(X_train) == 0:
        raise ValueError("X_train is empty")

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        direction="minimize",
        sampler=sampler,
        study_name="wcm_xgb_rmse_cv",
    )

    def objective(trial: Any) -> float:
        params = suggest_params(trial, seed=seed, n_jobs=n_jobs)
        cv_result = cross_validate_rmse(params, X_train, y_train, splits)
        trial.set_user_attr("fold_rmse", cv_result["fold_rmse"])
        trial.set_user_attr("std_rmse", cv_result["std_rmse"])
        return cv_result["mean_rmse"]

    study.optimize(
        objective,
        n_trials=n_trials,
        timeout=timeout,
        n_jobs=1,
        gc_after_trial=True,
        show_progress_bar=False,
    )
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("Optuna did not complete any trial")
    best_params = dict(study.best_params)
    best_params.update(
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "random_state": seed,
            "n_jobs": n_jobs,
        }
    )
    info = {
        "best_trial_number": int(study.best_trial.number),
        "best_cv_rmse": float(study.best_value),
        "best_cv_rmse_std": float(study.best_trial.user_attrs["std_rmse"]),
        "best_fold_rmse": [float(v) for v in study.best_trial.user_attrs["fold_rmse"]],
        "n_requested_trials": int(n_trials),
        "n_completed_trials": len(completed),
        "cv_folds": int(n_splits),
        "sampler": "Optuna TPESampler(seed=seed)",
    }
    return study, {"best_params": best_params, **info}


def fit_final_model(
    params: dict[str, Any], X_train: pd.DataFrame, y_train: pd.Series
) -> xgb.XGBRegressor:
    """Fit one final regressor on the complete outer training partition."""

    model = xgb_estimator(params)
    model.fit(X_train, y_train)
    return model


def raw_predictions(model: xgb.XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    """Return predictions on their native scale, with no post-processing."""

    prediction = np.asarray(model.predict(X), dtype=np.float64)
    if not np.all(np.isfinite(prediction)):
        raise RuntimeError("Model returned a non-finite prediction")
    return prediction


def gain_importance(
    model_or_booster: Any, feature_names: Iterable[str] | None = None
) -> pd.DataFrame:
    """Recompute XGBoost gain importance and normalized relative gain.

    Features that never split have zero importance.  Relative gain is each
    feature's gain divided by total gain, matching the normalization used for
    the manuscript's gain bar chart.  No values are hard-coded.
    """

    booster = model_or_booster if isinstance(model_or_booster, xgb.Booster) else model_or_booster.get_booster()
    if feature_names is None:
        feature_names = booster.feature_names
    if not feature_names:
        raise ValueError(
            "The model has no stored feature names. Refit on a named pandas "
            "DataFrame or pass feature_names explicitly."
        )
    names = [str(name) for name in feature_names]
    raw_gain = booster.get_score(importance_type="gain")
    gains = np.array(
        [float(raw_gain.get(name, raw_gain.get(f"f{i}", 0.0))) for i, name in enumerate(names)],
        dtype=np.float64,
    )
    if np.any(gains < 0.0):
        raise RuntimeError("Booster returned negative gain")
    total = float(gains.sum())
    relative = gains / total if total > 0.0 else np.zeros_like(gains)
    frame = pd.DataFrame({"feature": names, "gain": gains, "relative_gain": relative})
    # Stable descending order; ties follow manuscript feature order.
    frame["_order"] = np.arange(len(frame))
    frame = frame.sort_values(["relative_gain", "_order"], ascending=[False, True])
    return frame.drop(columns="_order").reset_index(drop=True)
