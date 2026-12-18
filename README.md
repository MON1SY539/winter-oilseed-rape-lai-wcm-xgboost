# WCM–XGBoost reference code for winter oilseed rape LAI retrieval

This repository is a **cleaned reference implementation reconstructed from the manuscript's Methods and surviving scientific code fragments**. It is not the original project archive and does not include original trained artifacts. Running it on new data produces new outputs; it does not by itself reproduce historical reported scores.

## Files

| File | Purpose |
|---|---|
| `scripts/01_calibrate_wcm.py` | Four-parameter RVI-weighted WCM calibration by differential evolution; both polarizations fitted and lower-RMSE polarization selected per subset. |
| `scripts/02_train_xgboost.py` | Optuna TPE tuning inside outer training data only, five-fold CV minimizing RMSE, untouched holdout evaluation, native/raw predictions only. |
| `scripts/03_feature_importance.py` | Recompute gain importance from a saved final booster; no hand-entered importance values. |
| `src/wcm_xgb/wcm.py` | Forward equations (4)–(5), RVI, DE calibration, metrics support. |
| `src/wcm_xgb/modeling.py` | Stratified split/CV, XGBoost tuning and gain importance. |
| `src/wcm_xgb/data.py`, `metrics.py`, `__init__.py` | Input checks, metrics and package exports. |
| `requirements.txt` | Python dependencies. |

## Install and run

Python 3.10+ is required; validation used Python 3.12.4, NumPy 2.5.5, SciPy 1.18.1, pandas 2.3.3, scikit-learn 1.10.0, XGBoost 3.4.1 and Optuna 4.9.0.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt

# 1. Calibrate private WCM table (lai, sm fraction, theta_deg, vv_db, vh_db, subset)
python scripts/01_calibrate_wcm.py --input private_data/wcm.csv --output-dir results/wcm

# 2. Train on private, pre-assembled modeling table with nine named predictors
python scripts/02_train_xgboost.py --data private_data/modeling.csv --output-dir results/xgb

# 3. Recompute gain importance from the final model
python scripts/03_feature_importance.py --model results/xgb/xgboost_final.json --output-dir results/importance --plot
```

Full data-column definitions, settings and limitations are in the extended documentation of the authors' working release. Key definitions:

- WCM: `RVI = 4*VH/(VH+VV)` on linear intensities; `tau2=exp(-2*B*LAI/cos(theta))`; `sigma_total=RVI*A*LAI*cos(theta)*(1-tau2)+(1-RVI)*(C*sm+D)*tau2`; simulations are compared with dB observations. Defaults: NP=60, G=500, F=0.7, CR=0.9, 10 runs per subset/polarization, A,B in [0.001,0.2], C,D in [0,1].
- XGBoost: outer 70:30 split stratified by stage × LAI class (seed 42), Optuna TPE 200 trials, mean RMSE over stratified five-fold CV on outer training only, final refit then single raw-prediction evaluation. No stretching/clipping, no synthetic target, no test-set early stopping.
- Importance: `booster.get_score(importance_type="gain")`, normalized by total gain; zero for features never used in a split.

## Data and limitations

Sentinel-1A GRD imagery is freely available from the [Copernicus Data Space Ecosystem](https://dataspace.copernicus.eu/). Private field observations (LAI, soil moisture, sampling locations) and unprepared original field tables are **not** included and should not be uploaded. The XGBoost script reads a private prepared modeling table; it does not construct leakage-prone WCM predictors from observed LAI. `tau2`, `sigma_veg`, `sigma_soil` in WCM forward diagnostics are in-sample checks using observed LAI and must not be fed to the supervised model as predictors of that same LAI.

The public code is provided for transparency and inspection. It does not guarantee editorial acceptance and must not be described as reproducing the manuscript's reported R²/RMSE unless verified with the genuine full data.
