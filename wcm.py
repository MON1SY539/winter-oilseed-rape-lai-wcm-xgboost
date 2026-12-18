"""RVI-weighted water-cloud model and its differential-evolution calibration.

The forward equations follow Eqs. (4) and (5) of the manuscript and the
surviving scientific fragments (for example, ``02.py`` and ``021.py``):

    RVI = 4 * sigma_VH / (sigma_VH + sigma_VV)
    tau2 = exp(-2 * B * LAI / cos(theta))
    sigma_V = RVI * A * LAI * cos(theta) * (1 - tau2)
    sigma_S = (1 - RVI) * (C * ms + D) * tau2
    sigma_total = sigma_V + sigma_S

The forward equation is evaluated on non-negative linear intensities;
simulations are converted to dB before residuals against observed dB values
are formed.  Soil moisture is fractional volumetric water content and theta
is in degrees.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Sequence
import warnings

import numpy as np
from scipy.optimize import differential_evolution

PARAM_NAMES: tuple[str, ...] = ("A", "B", "C", "D")

# Bounds stated for the final four-parameter model in manuscript Sec. 2.5.
WCM_BOUNDS: tuple[tuple[float, float], ...] = (
    (0.001, 0.200),  # A: canopy scattering scale
    (0.001, 0.200),  # B: canopy attenuation
    (0.0, 1.0),      # C: soil-moisture sensitivity
    (0.0, 1.0),      # D: soil scattering offset
)

POWER_FLOOR = 1e-12


@dataclass(frozen=True)
class CalibrationSettings:
    """Numerical settings for calibrating one subset and polarization.

    ``population_size`` is the total number of individuals (NP), not SciPy's
    multiplier.  With four parameters, NP=60 corresponds to SciPy
    ``popsize=15`` because SciPy multiplies by the number of parameters.
    """

    population_size: int = 60
    max_generations: int = 500
    mutation: float = 0.7
    crossover: float = 0.9
    replicates: int = 10
    seed: int = 42
    tolerance: float = 1e-8
    polish: bool = True

    def __post_init__(self) -> None:
        if self.population_size < 20:
            raise ValueError("population_size must be at least 20 for four parameters")
        if self.max_generations < 1:
            raise ValueError("max_generations must be positive")
        if self.replicates < 1:
            raise ValueError("replicates must be positive")
        if not 0.0 < self.mutation < 2.0:
            # SciPy also accepts sequences or dithering tuples; this CLI keeps
            # the scalar F specified in the manuscript.
            raise ValueError("mutation must be a scalar in (0, 2)")
        if not 0.0 <= self.crossover <= 1.0:
            raise ValueError("crossover must be in [0, 1]")


def _as_float_array(value: object, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return array


def db_to_linear(db: object) -> np.ndarray:
    """Convert a power/backscatter value in dB to a linear value."""

    return np.power(10.0, _as_float_array(db, "db") / 10.0)


def linear_to_db(linear: object, floor: float = POWER_FLOOR) -> np.ndarray:
    """Convert a non-negative linear power to dB using a documented floor."""

    values = _as_float_array(linear, "linear")
    if np.any(values < 0.0):
        raise ValueError("linear power must be non-negative")
    if floor <= 0.0:
        raise ValueError("floor must be positive")
    return 10.0 * np.log10(np.maximum(values, floor))


def radar_vegetation_index(
    vv_db: object, vh_db: object, *, clip: bool = True
) -> np.ndarray:
    """Dual-polarization RVI of Eq. (4), evaluated on linear intensities.

    RVI = 4 * sigma_VH / (sigma_VH + sigma_VV).

    With non-negative inputs the expression lies in [0, 4].  The optional
    clip to that mathematical support only guards floating-point round-off;
    it does NOT silently clip RVI to [0, 1].  Values above one are possible
    when cross-polarized return exceeds one third of the co-polarized return.
    Such values make (1 - RVI) negative in Eq. (5), which must be considered
    explicitly by the analyst.
    """

    vv_db_array = _as_float_array(vv_db, "vv_db")
    vh_db_array = _as_float_array(vh_db, "vh_db")
    if vv_db_array.shape != vh_db_array.shape:
        raise ValueError("vv_db and vh_db must have identical shapes")
    vv_linear = db_to_linear(vv_db_array)
    vh_linear = db_to_linear(vh_db_array)
    denominator = vv_linear + vh_linear
    if np.any(denominator <= 0.0):
        raise ValueError("sigma_VV + sigma_VH must be positive for every sample")
    rvi = 4.0 * vh_linear / denominator
    return np.clip(rvi, 0.0, 4.0) if clip else rvi


def wcm_components(
    parameters: Sequence[float],
    lai: object,
    soil_moisture: object,
    theta_deg: object,
    rvi: object,
    *,
    warn_outside_rvi_unit_interval: bool = True,
) -> dict[str, np.ndarray]:
    """Evaluate the RVI-weighted WCM and return all scattering components.

    Parameters
    ----------
    parameters:
        Four coefficients ``(A, B, C, D)``.
    lai:
        Leaf area index in m2 m-2.
    soil_moisture:
        Volumetric surface soil moisture in m3 m-3 (fraction, not percent).
    theta_deg:
        Local incidence angle in degrees, strictly between 0 and 90.
    rvi:
        Radar vegetation index from :func:`radar_vegetation_index`.

    Returns
    -------
    dict
        ``sigma_total``, ``sigma_veg``, ``sigma_soil`` (linear power) and
        two-way transmissivity ``tau2``.  Arrays are mutually broadcast.
    """

    params = np.asarray(parameters, dtype=np.float64)
    if params.ndim != 1 or params.size != 4:
        raise ValueError("parameters must be a one-dimensional sequence (A, B, C, D)")
    if not np.all(np.isfinite(params)):
        raise ValueError("parameters contain NaN or infinite values")
    A, B, C, D = params

    arrays = np.broadcast_arrays(
        _as_float_array(lai, "lai"),
        _as_float_array(soil_moisture, "soil_moisture"),
        _as_float_array(theta_deg, "theta_deg"),
        _as_float_array(rvi, "rvi"),
    )
    lai_a, sm_a, theta_a, rvi_a = arrays
    if np.any(lai_a < 0.0):
        raise ValueError("lai must be non-negative")
    if np.any(sm_a < 0.0):
        raise ValueError("soil_moisture must be non-negative")
    if np.any((theta_a <= 0.0) | (theta_a >= 90.0)):
        raise ValueError("theta_deg must lie strictly between 0 and 90 degrees")
    if np.any((rvi_a < 0.0) | (rvi_a > 4.0)):
        raise ValueError("rvi must lie in [0, 4]")
    outside_unit = int(np.count_nonzero((rvi_a < 0.0) | (rvi_a > 1.0)))
    if outside_unit and warn_outside_rvi_unit_interval:
        warnings.warn(
            f"{outside_unit} RVI value(s) lie outside [0, 1]; (1 - RVI) in Eq. (5) "
            "is therefore negative for those samples. The equation is evaluated "
            "literally; inspect these samples before interpreting parameters.",
            RuntimeWarning,
            stacklevel=2,
        )

    cos_theta = np.cos(np.radians(theta_a))
    tau2 = np.exp(-2.0 * B * lai_a / cos_theta)
    sigma_veg = rvi_a * A * lai_a * cos_theta * (1.0 - tau2)
    sigma_soil = (1.0 - rvi_a) * (C * sm_a + D) * tau2
    sigma_total = sigma_veg + sigma_soil
    return {
        "sigma_total": sigma_total,
        "sigma_veg": sigma_veg,
        "sigma_soil": sigma_soil,
        "tau2": tau2,
    }


def wcm_backscatter_db(
    parameters: Sequence[float],
    lai: object,
    soil_moisture: object,
    theta_deg: object,
    rvi: object,
    *,
    floor: float = POWER_FLOOR,
    warn_outside_rvi_unit_interval: bool = True,
) -> np.ndarray:
    """Total simulated backscatter in dB from Eq. (5).

    Linear power at or below zero is mapped to ``floor`` before taking the
    logarithm.  This matters only for the non-physical RVI > 1 case, in which
    the literal (1 - RVI) weight can make the total negative; such samples
    receive a very large dB residual during calibration and are flagged by
    validation rather than silently treated as ordinary fits.
    """

    components = wcm_components(
        parameters,
        lai,
        soil_moisture,
        theta_deg,
        rvi,
        warn_outside_rvi_unit_interval=warn_outside_rvi_unit_interval,
    )
    return linear_to_db(np.maximum(components["sigma_total"], 0.0), floor=floor)


def _validate_calibration_arrays(
    lai: object,
    soil_moisture: object,
    theta_deg: object,
    rvi: object,
    observed_db: object,
) -> tuple[np.ndarray, ...]:
    arrays = [
        _as_float_array(value, name)
        for value, name in [
            (lai, "lai"),
            (soil_moisture, "soil_moisture"),
            (theta_deg, "theta_deg"),
            (rvi, "rvi"),
            (observed_db, "observed_db"),
        ]
    ]
    if any(array.ndim != 1 for array in arrays):
        raise ValueError("all calibration inputs must be one-dimensional")
    if len({array.size for array in arrays}) != 1:
        raise ValueError("all calibration inputs must have the same length")
    if arrays[0].size < 2:
        raise ValueError("at least two complete observations are required")
    # Trigger the same input checks as forward evaluation, suppressing only
    # the repeated RVI warning for candidate parameter vectors.
    wcm_components(
        np.array([0.01, 0.01, 0.01, 0.01]),
        arrays[0],
        arrays[1],
        arrays[2],
        arrays[3],
        warn_outside_rvi_unit_interval=False,
    )
    return tuple(arrays)  # type: ignore[return-value]


def calibration_objective(
    parameters: Sequence[float],
    lai: np.ndarray,
    soil_moisture: np.ndarray,
    theta_deg: np.ndarray,
    rvi: np.ndarray,
    observed_db: np.ndarray,
) -> float:
    """Sum of squared dB residuals minimized by differential evolution."""

    simulated_db = wcm_backscatter_db(
        parameters,
        lai,
        soil_moisture,
        theta_deg,
        rvi,
        warn_outside_rvi_unit_interval=False,
    )
    residual = simulated_db - observed_db
    value = float(np.sum(residual**2))
    return value if np.isfinite(value) else float("inf")


def fit_wcm_de(
    lai: object,
    soil_moisture: object,
    theta_deg: object,
    rvi: object,
    observed_db: object,
    *,
    bounds: Sequence[tuple[float, float]] = WCM_BOUNDS,
    settings: CalibrationSettings | None = None,
    progress: Callable[[dict[str, object]], None] | None = None,
) -> dict[str, object]:
    """Calibrate the four WCM parameters with repeated DE runs.

    The objective is the residual sum of squares in the dB domain.  Using
    SSE rather than its square-root RMSE changes neither the global minimizer
    nor the ranking of runs for a fixed subset.  Each replicate uses a
    deterministic consecutive seed derived from ``settings.seed``; the
    parameters with the smallest objective among the replicates are kept.
    """

    settings = settings or CalibrationSettings()
    if len(bounds) != 4:
        raise ValueError("exactly four parameter bounds are required")
    for lower, upper in bounds:
        if not np.isfinite(lower) or not np.isfinite(upper) or lower > upper:
            raise ValueError(f"invalid parameter bounds: {(lower, upper)}")

    y_lai, y_sm, y_theta, y_rvi, y_observed = _validate_calibration_arrays(
        lai, soil_moisture, theta_deg, rvi, observed_db
    )
    if np.any((y_rvi < 0.0) | (y_rvi > 1.0)):
        warnings.warn(
            "Some calibration RVI values lie outside [0, 1]; Eq. (5) then "
            "contains a negative soil weight. Results may be non-physical.",
            RuntimeWarning,
            stacklevel=2,
        )

    n_parameters = len(bounds)
    # scipy multiplies popsize by the number of parameters.  Round upward so
    # the actual population is never smaller than requested.
    multiplier = max(5, int(np.ceil(settings.population_size / n_parameters)))
    actual_population = multiplier * n_parameters
    trials: list[dict[str, object]] = []
    best_result = None
    best_seed: int | None = None

    def objective(parameters: np.ndarray) -> float:
        return calibration_objective(
            parameters, y_lai, y_sm, y_theta, y_rvi, y_observed
        )

    for replicate in range(settings.replicates):
        run_seed = settings.seed + replicate
        result = differential_evolution(
            objective,
            bounds=list(bounds),
            strategy="best1bin",
            maxiter=settings.max_generations,
            popsize=multiplier,
            tol=settings.tolerance,
            atol=0.0,
            mutation=settings.mutation,
            recombination=settings.crossover,
            seed=run_seed,
            polish=settings.polish,
            updating="immediate",
            workers=1,
            disp=False,
        )
        record: dict[str, object] = {
            "replicate": replicate,
            "seed": run_seed,
            "success": bool(result.success),
            "message": str(result.message),
            "nfev": int(result.nfev),
            "nit": int(result.nit),
            "objective_sse_db2": float(result.fun),
            "n_observations": int(y_lai.size),
        }
        for name, value in zip(PARAM_NAMES, result.x):
            record[name] = float(value)
        if progress is not None:
            progress(record)
        trials.append(record)
        if best_result is None or float(result.fun) < float(best_result.fun):
            best_result = result
            best_seed = run_seed

    assert best_result is not None and best_seed is not None
    best_parameters = {name: float(value) for name, value in zip(PARAM_NAMES, best_result.x)}
    return {
        "parameters": best_parameters,
        "vector": [best_parameters[name] for name in PARAM_NAMES],
        "objective_sse_db2": float(best_result.fun),
        "best_seed": int(best_seed),
        "n_observations": int(y_lai.size),
        "bounds": {name: [float(lower), float(upper)] for name, (lower, upper) in zip(PARAM_NAMES, bounds)},
        "settings": {
            **asdict(settings),
            "requested_population_size": int(settings.population_size),
            "actual_population_size": int(actual_population),
            "scipy_popsize_multiplier": int(multiplier),
            "objective": "sum of squared dB residuals (SSE)",
        },
        "trials": trials,
    }
