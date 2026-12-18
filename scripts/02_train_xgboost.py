#!/usr/bin/env python3
"""Train the WCM-XGBoost model with leakage-conscious nested evaluation.

Protocol implemented (manuscript Sec. 2.6):

1. one stratified 70:30 outer split by growth stage and LAI class (seed 42);
2. Optuna TPE search (default 200 trials) minimizing mean RMSE from
   stratified five-fold CV inside the outer training set only;
3. refit on the full outer training set and evaluate raw predictions once on
   the untouched test set.

There is deliberately no prediction stretching/clipping, no synthetic target,
no hard-coded score, and no early stopping on the test partition.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wcm_xgb.data import add_lai_class_by_stage, ensure_finite, read_table, require_columns
from wcm_xgb.metrics import regression_metrics
from wcm_xgb.modeling import (
    FEATURE_SETS,
    STAGE_COLUMN,
    TARGET,
    choose_cv_strata,
    fit_final_model,
    gain_importance,
    raw_predictions,
    resolve_feature_names,
    stratified_holdout,
    tune_xgboost,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data", required=True, help="Modeling CSV/XLSX, one row per sample")
    parser.add_argument("--output-dir", default="results/xgboost")
    parser.add_argument(
        "--feature-set",
        choices=sorted(FEATURE_SETS),
        default="coupled",
        help="coupled = nine paper predictors; original_sar_sm = six raw SAR/RVI/angle/SM predictors.",
    )
    parser.add_argument(
        "--features",
        nargs="+",
        default=None,
        help="Optional explicit ordered column list; overrides --feature-set.",
    )
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = read_table(args.data)
    if args.features:
        features = resolve_feature_names("explicit", args.features)
        feature_set_name = "explicit"
    else:
        features = resolve_feature_names(args.feature_set)
        feature_set_name = args.feature_set

    require_columns(frame, [TARGET, STAGE_COLUMN, *features], "Modeling table")
    if frame[TARGET].isna().any():
        raise ValueError("Target lai contains missing values; curate the analysis table first")
    ensure_finite(frame, [TARGET, *features], "Modeling table")
    if (frame[TARGET] < 0).any():
        raise ValueError("LAI cannot be negative")
    frame = frame.reset_index(drop=True)
    if "lai_class" not in frame.columns:
        frame, class_thresholds = add_lai_class_by_stage(frame)
    else:
        if frame["lai_class"].isna().any():
            raise ValueError("lai_class contains missing values")
        frame["lai_class"] = frame["lai_class"].astype(str).str.lower()
        if not set(frame["lai_class"]).issubset({"low", "high"}):
            raise ValueError("lai_class must contain only 'low' and 'high'")
        class_thresholds = None
    # Retain the original row number before subsetting for a transparent audit trail.
    frame["_source_row_index"] = np.arange(len(frame))
    train, test = stratified_holdout(
        frame, test_size=args.test_size, seed=args.seed
    )
    if len(train) + len(test) != len(frame):
        raise AssertionError("Split did not conserve all samples")

    X_train = train[features].astype(float)
    y_train = train[TARGET].astype(float)
    cv_labels, cv_strategy = choose_cv_strata(train, n_splits=args.cv_folds)
    print(
        f"Outer split: training n={len(train)}, test n={len(test)}; "
        f"features={len(features)}; CV={args.cv_folds} folds ({cv_strategy})"
    )
    print(f"Optuna TPE: {args.n_trials} trials minimizing mean CV RMSE on training set only")
    study, tuning = tune_xgboost(
        X_train,
        y_train,
        n_trials=args.n_trials,
        n_splits=args.cv_folds,
        seed=args.seed,
        n_jobs=args.n_jobs,
        timeout=args.timeout_seconds,
        cv_labels=cv_labels,
    )
    study.trials_dataframe().to_csv(out / "optuna_trials.csv", index=False)
    print(
        f"Best trial #{tuning['best_trial_number']}: mean CV RMSE="
        f"{tuning['best_cv_rmse']:.6f} +/- {tuning['best_cv_rmse_std']:.6f} (population std across folds)"
    )

    final_model = fit_final_model(tuning["best_params"], X_train, y_train)
    final_model.save_model(str(out / "xgboost_final.json"))

    predictions = pd.DataFrame(
        {
            "source_row_index": frame["_source_row_index"].to_numpy(dtype=int),
            "split": np.where(frame.index.isin(train.index), "training", "test"),
        }
    )
    if "sample_id" in frame.columns:
        predictions.insert(0, "sample_id", frame["sample_id"].astype(str).to_numpy())
    predictions["observed_lai"] = frame[TARGET].to_numpy(float)
    predictions["predicted_lai"] = raw_predictions(final_model, frame[features].astype(float))
    predictions["residual"] = predictions["predicted_lai"] - predictions["observed_lai"]
    predictions["absolute_error"] = predictions["residual"].abs()
    predictions.to_csv(out / "predictions_raw.csv", index=False)

    # Metrics are computed on native, untransformed predictions.
    metric_rows = []
    for name, mask in [
        ("training", predictions["split"].eq("training")),
        ("test", predictions["split"].eq("test")),
        ("all", pd.Series(True, index=predictions.index)),
    ]:
        selected = predictions.loc[mask]
        scores = regression_metrics(selected["observed_lai"], selected["predicted_lai"])
        metric_rows.append({"dataset": name, **scores})
    metrics_frame = pd.DataFrame(metric_rows)[["dataset", "n", "r2", "rmse", "mae", "bias"]]
    metrics_frame.to_csv(out / "metrics.csv", index=False)

    importance = gain_importance(final_model, features)
    importance.to_csv(out / "feature_importance_gain.csv", index=False)

    train["split"] = "training"
    test["split"] = "test"
    assignment = pd.concat([train, test], axis=0).sort_values("_source_row_index")
    assignment_cols = ["_source_row_index", "split"]
    if "sample_id" in assignment.columns:
        assignment_cols.insert(0, "sample_id")
    assignment[assignment_cols].to_csv(out / "split_assignment.csv", index=False)

    import optuna
    import sklearn
    import xgboost

    metadata = {
        "purpose": "New training run of the cleaned reference implementation; outputs are not original manuscript results",
        "input_file": Path(args.data).name,
        "n_samples": int(len(frame)),
        "target": TARGET,
        "feature_set": feature_set_name,
        "features": features,
        "feature_importance": "booster.get_score(importance_type='gain'), normalized by total gain; zero for unused features",
        "outer_split": {
            "test_size": args.test_size,
            "random_state": args.seed,
            "stratification": "growth stage x LAI class",
            "n_train": int(len(train)),
            "n_test": int(len(test)),
        },
        "lai_class_thresholds_if_derived": class_thresholds,
        "cv": {
            "n_splits": args.cv_folds,
            "shuffle": True,
            "random_state": args.seed,
            "strata": cv_strategy,
            "objective": "mean validation RMSE across folds; lower is better",
            "test_set_used": False,
            "early_stopping_used": False,
        },
        "tuning": tuning,
        "search_space": {
            "n_estimators": [200, 1200, "integer step 50"],
            "max_depth": [3, 10],
            "learning_rate": [0.01, 0.30, "log"],
            "subsample": [0.5, 1.0],
            "colsample_bytree": [0.5, 1.0],
            "min_child_weight": [1.0, 10.0],
            "gamma": [0.0, 5.0],
            "reg_alpha": [1e-8, 10.0, "log"],
            "reg_lambda": [1e-8, 10.0, "log"],
        },
        "prediction_postprocessing": "none; raw native XGBoost output",
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "optuna": optuna.__version__,
        },
    }
    (out / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)),
        encoding="utf-8",
    )
    print("\nAccuracy on raw predictions:")
    print(metrics_frame.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nGain importance recomputed from the fitted booster:")
    print(importance.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nOutputs written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
