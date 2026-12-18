#!/usr/bin/env python3
"""Recompute normalized XGBoost gain importance from a saved final model.

This is the reproducibility replacement for the archived plotting snippets
that contained hand-entered importance arrays.  No numeric importance is
present in this file: every value is read from the booster.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wcm_xgb.modeling import gain_importance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Saved XGBoost model (.json or legacy format)")
    parser.add_argument("--output-dir", default="results/importance")
    parser.add_argument("--plot", action="store_true", help="Also save a bar chart of recomputed relative gain")
    parser.add_argument("--display-names", action="store_true", help="Use manuscript-style labels in the plot/CSV")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    booster = xgb.Booster(model_file=str(model_path))
    canonical = list(booster.feature_names) if booster.feature_names else None
    importance = gain_importance(booster, canonical)
    if args.display_names:
        display = {
            "vv_linear": "VV_linear",
            "vh_linear": "VH_linear",
            "vv_vh_ratio": "VV/VH",
            "rvi": "RVI",
            "theta_deg": "θ",
            "tau2": "τ²",
            "sigma_veg": "σ⁰veg",
            "sigma_soil": "σ⁰soil",
            "sm": "SM",
        }
        importance["display_feature"] = importance["feature"].map(lambda x: display.get(x, x))
    importance.to_csv(out / "feature_importance_gain.csv", index=False)
    metadata = {
        "model_file": model_path.name,
        "importance_type": "gain",
        "normalization": "each feature gain / sum of gains over all model features",
        "total_gain": float(importance["gain"].sum()),
        "n_features": int(len(importance)),
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "xgboost": xgb.__version__,
        },
    }
    (out / "importance_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(importance.to_string(index=False, float_format=lambda x: f"{x:.8g}"))

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plot_frame = importance.iloc[::-1]  # largest importance at the top
        label_col = "display_feature" if args.display_names and "display_feature" in plot_frame else "feature"
        fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=160)
        ax.barh(plot_frame[label_col], plot_frame["relative_gain"], color="#4C72B0")
        ax.set_xlabel("Relative gain")
        ax.set_ylabel("Predictor")
        ax.set_title("XGBoost gain importance recomputed from saved model")
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        fig.savefig(out / "feature_importance_gain.png", bbox_inches="tight")
        plt.close(fig)
    print(f"\nOutputs written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
