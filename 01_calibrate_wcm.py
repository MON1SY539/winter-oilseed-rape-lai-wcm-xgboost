#!/usr/bin/env python3
"""Calibrate the four-parameter RVI-weighted WCM by differential evolution.

Default numerical settings follow the final method description in the
manuscript: NP=60, G=500, F=0.7, CR=0.9, ten independent runs per subset,
A,B in [0.001, 0.200], C,D in [0, 1].  Both VV and VH are fitted for each
subset and the polarization with the lower fitted-backscatter RMSE is kept.

This script is a cleaned reference implementation and does not bundle any
field observations.  It never adds noise to LAI or any other target.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wcm_xgb.data import ensure_finite, read_table, require_columns, subset_labels
from wcm_xgb.metrics import regression_metrics
from wcm_xgb.wcm import (
    PARAM_NAMES,
    CalibrationSettings,
    fit_wcm_de,
    linear_to_db,
    radar_vegetation_index,
    wcm_components,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", required=True, help="CSV/XLSX table, one row per observation")
    parser.add_argument("--output-dir", default="results/wcm_calibration")
    parser.add_argument(
        "--polarizations",
        nargs="+",
        default=["VV", "VH"],
        choices=["VV", "VH", "vv", "vh"],
        help="Fit these polarizations in each subset and retain the best (default: both).",
    )
    parser.add_argument("--population-size", type=int, default=60, help="Total NP per run")
    parser.add_argument("--max-generations", type=int, default=500, help="G per run")
    parser.add_argument("--mutation", type=float, default=0.7, help="DE scale factor F")
    parser.add_argument("--crossover", type=float, default=0.9, help="DE crossover probability CR")
    parser.add_argument("--replicates", type=int, default=10, help="Independent DE runs per subset/polarization")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument(
        "--no-polish",
        action="store_false",
        dest="polish",
        help="Disable SciPy's bounded local polishing after DE (polishing is on by default).",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frame = read_table(args.input)
    if "subset" not in frame.columns:
        if {"stage", "canopy_class"}.issubset(frame.columns):
            frame["subset"] = subset_labels(frame)
        else:
            raise ValueError(
                "WCM input needs a 'subset' column, or both 'stage' and 'canopy_class' "
                "(low/high). Subset labels must be fixed from the private study design."
            )
    required = ["subset", "lai", "sm", "theta_deg", "vv_db", "vh_db"]
    require_columns(frame, required, "WCM calibration table")
    subset_text = frame["subset"].astype(str).str.strip()
    if subset_text.eq("").any():
        raise ValueError("subset contains empty labels")
    frame["subset"] = subset_text
    ensure_finite(frame, ["lai", "sm", "theta_deg", "vv_db", "vh_db"], "WCM calibration table")
    if (frame["lai"] < 0).any() or (frame["sm"] < 0).any():
        raise ValueError("lai and sm must be non-negative")
    if frame["sm"].max() > 1.0:
        raise ValueError(
            "sm must be fractional volumetric soil moisture (m3 m-3), not percent. "
            f"Maximum found was {frame['sm'].max():.4f}; divide percentage values by 100."
        )
    if not frame["theta_deg"].between(0.0, 90.0, inclusive="neither").all():
        raise ValueError("theta_deg must lie strictly between 0 and 90 degrees")

    polarizations = list(dict.fromkeys(value.upper() for value in args.polarizations))
    for pol in polarizations:
        if f"{pol.lower()}_db" not in frame.columns:
            raise ValueError(f"Missing observed backscatter column '{pol.lower()}_db'")
    ensure_finite(frame, [f"{pol.lower()}_db" for pol in polarizations], "WCM calibration table")
    frame["rvi"] = radar_vegetation_index(frame["vv_db"], frame["vh_db"])

    settings = CalibrationSettings(
        population_size=args.population_size,
        max_generations=args.max_generations,
        mutation=args.mutation,
        crossover=args.crossover,
        replicates=args.replicates,
        seed=args.seed,
        tolerance=args.tolerance,
        polish=args.polish,
    )

    selected_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    all_trials: list[dict[str, object]] = []
    fitted_rows: list[pd.DataFrame] = []
    selected_summary: list[dict[str, object]] = []

    for subset in sorted(frame["subset"].unique()):
        subset_frame = frame.loc[frame["subset"] == subset].copy()
        n = len(subset_frame)
        if n < 2:
            raise ValueError(f"Subset '{subset}' has fewer than two observations")
        if n < 6:
            warnings.warn(f"Subset '{subset}' has only {n} observations; calibration will be unstable.", RuntimeWarning, stacklevel=2)
        outside = int((~subset_frame["rvi"].between(0.0, 1.0)).sum())
        if outside:
            warnings.warn(
                f"Subset '{subset}' has {outside} RVI value(s) outside [0,1]. "
                "Eq. (5) is evaluated literally; (1-RVI) is negative there.",
                RuntimeWarning,
                stacklevel=2,
            )
        lai = subset_frame["lai"].to_numpy(float)
        sm = subset_frame["sm"].to_numpy(float)
        theta = subset_frame["theta_deg"].to_numpy(float)
        rvi = subset_frame["rvi"].to_numpy(float)
        candidates: list[dict[str, object]] = []

        for pol in polarizations:
            observed_db = subset_frame[f"{pol.lower()}_db"].to_numpy(float)
            if not args.quiet:
                print(f"[{subset}] fitting {pol}: n={n}, replicates={settings.replicates}", flush=True)
            fitted = fit_wcm_de(
                lai,
                sm,
                theta,
                rvi,
                observed_db,
                settings=settings,
            )
            for trial in fitted["trials"]:
                all_trials.append({"subset": subset, "polarization": pol, **trial})
            vector = fitted["vector"]
            components = wcm_components(
                vector, lai, sm, theta, rvi, warn_outside_rvi_unit_interval=False
            )
            simulated_db = linear_to_db(components["sigma_total"])
            scores = regression_metrics(observed_db, simulated_db)
            row: dict[str, object] = {
                "subset": subset,
                "polarization": pol,
                "n": n,
                **fitted["parameters"],
                "objective_sse_db2": fitted["objective_sse_db2"],
                "rmse_db": scores["rmse"],
                "mae_db": scores["mae"],
                "bias_db": scores["bias"],
                "r2": scores["r2"],
                "best_replicate_seed": fitted["best_seed"],
                "rvi_outside_unit_interval_n": outside,
            }
            candidate_rows.append(row)
            candidates.append({**row, "_fitted": fitted, "_sim_db": simulated_db, "_components": components})
            if not args.quiet:
                print(
                    f"    A={row['A']:.6g} B={row['B']:.6g} C={row['C']:.6g} D={row['D']:.6g} "
                    f"R2={row['r2']:.4f} RMSE={row['rmse_db']:.4f} dB",
                    flush=True,
                )

        # Lower dB RMSE is the selection criterion; SSE ranking is equivalent
        # within a subset because its sample size is fixed.
        chosen = min(candidates, key=lambda item: (float(item["rmse_db"]), -float(item["r2"])))
        chosen_pol = str(chosen["polarization"])
        for item in candidates:
            item["selected"] = item["polarization"] == chosen_pol
        # Drop private helper objects before writing candidates CSV.
        for existing in candidate_rows:
            existing.setdefault("selected", existing["polarization"] == chosen_pol and existing["subset"] == subset)
        selected_summary.append(
            {
                "subset": subset,
                "selected_polarization": chosen_pol,
                "n": n,
                "A": float(chosen["A"]),
                "B": float(chosen["B"]),
                "C": float(chosen["C"]),
                "D": float(chosen["D"]),
                "r2": float(chosen["r2"]),
                "rmse_db": float(chosen["rmse_db"]),
            }
        )
        selected_rows.append(
            {key: value for key, value in chosen.items() if not key.startswith("_")}
        )
        diag = pd.DataFrame(
            {
                "subset": subset,
                "polarization": chosen_pol,
                "observed_db": subset_frame[f"{chosen_pol.lower()}_db"].to_numpy(float),
                "simulated_db": chosen["_sim_db"],
                "residual_db": chosen["_sim_db"] - subset_frame[f"{chosen_pol.lower()}_db"].to_numpy(float),
                "tau2": chosen["_components"]["tau2"],
                "sigma_veg_power": chosen["_components"]["sigma_veg"],
                "sigma_soil_power": chosen["_components"]["sigma_soil"],
            }
        )
        if "sample_id" in subset_frame.columns:
            diag.insert(0, "sample_id", subset_frame["sample_id"].astype(str).to_numpy())
        fitted_rows.append(diag)

    # Recompute `selected` cleanly from the chosen polarization per subset.
    selected_map = {row["subset"]: row["selected_polarization"] for row in selected_summary}
    for row in candidate_rows:
        row["selected"] = row["polarization"] == selected_map[str(row["subset"])]

    candidates_frame = pd.DataFrame(candidate_rows)
    selected_frame = pd.DataFrame(selected_rows)
    trials_frame = pd.DataFrame(all_trials)
    diagnostics = pd.concat(fitted_rows, ignore_index=True)

    candidates_frame.to_csv(out / "wcm_candidate_models.csv", index=False)
    selected_frame.to_csv(out / "wcm_parameters_selected.csv", index=False)
    trials_frame.to_csv(out / "wcm_de_runs.csv", index=False)
    diagnostics.to_csv(out / "wcm_forward_fit_diagnostics.csv", index=False)
    metadata = {
        "purpose": "Cleaned reference WCM calibration; not original stored results",
        "input_file": Path(args.input).name,
        "n_rows": int(len(frame)),
        "subsets": selected_summary,
        "settings": {
            "population_size_NP": settings.population_size,
            "max_generations_G": settings.max_generations,
            "mutation_F": settings.mutation,
            "crossover_CR": settings.crossover,
            "independent_runs_per_subset_polarization": settings.replicates,
            "base_seed": settings.seed,
            "tolerance": settings.tolerance,
            "polish": settings.polish,
            "bounds": {"A": [0.001, 0.2], "B": [0.001, 0.2], "C": [0.0, 1.0], "D": [0.0, 1.0]},
            "objective": "sum of squared residuals between simulated and observed backscatter in dB",
            "selection": "lowest fitted-backscatter RMSE among fitted polarizations within each subset",
        },
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
    }
    (out / "wcm_calibration_config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\nSelected calibration:")
    print(selected_frame[["subset", "polarization", "n", *PARAM_NAMES, "r2", "rmse_db"]].to_string(index=False))
    print(f"\nOutputs written to {out}")
    print("NOTE: tau2/sigma_* in wcm_forward_fit_diagnostics.csv are forward diagnostics computed with observed LAI; do not use them as XGBoost predictors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
