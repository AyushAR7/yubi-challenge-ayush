"""Benchmark yield curve models (Nelson-Siegel zero-rate parameterization)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

ArrayLike = Union[float, int, np.ndarray]


@dataclass(frozen=True)
class NelsonSiegelParams:
    """Nelson-Siegel continuous-compounding zero-rate curve parameters.

    z(t) = beta0 + beta1 * ((1 - exp(-t/tau)) / (t/tau))
                 + beta2 * (((1 - exp(-t/tau)) / (t/tau)) - exp(-t/tau))
    """

    beta0: float
    beta1: float
    beta2: float
    tau: float = 2.0

    def __post_init__(self) -> None:
        for name, val in (
            ("beta0", self.beta0),
            ("beta1", self.beta1),
            ("beta2", self.beta2),
            ("tau", self.tau),
        ):
            if not np.isfinite(val):
                raise ValueError(f"Curve parameter '{name}' must be finite, got {val}.")
        if self.tau <= 0.0:
            raise ValueError(f"Curve parameter 'tau' must be > 0, got {self.tau}.")


def _ns_loadings(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable Nelson-Siegel slope and curvature loadings for u = t / tau."""
    small = u < 1e-6
    u_safe = np.where(small, 1.0, u)
    exp_u = np.exp(-u_safe)
    f1_general = -np.expm1(-u_safe) / u_safe
    f2_general = f1_general - exp_u

    # Second-order Taylor expansion near u = 0 avoids 0/0 and cancellation error.
    f1_small = 1.0 - 0.5 * u + (u * u) / 6.0
    f2_small = 0.5 * u - (u * u) / 3.0

    factor1 = np.where(small, f1_small, f1_general)
    factor2 = np.where(small, f2_small, f2_general)
    return factor1, factor2


def zero_rate(t: ArrayLike, params: NelsonSiegelParams) -> Union[float, np.ndarray]:
    """Evaluate continuous zero rate z(t) for scalar or array maturities t >= 0."""
    is_scalar = np.ndim(t) == 0
    t_arr = np.asarray(t, dtype=np.float64)
    if not np.all(np.isfinite(t_arr)):
        raise ValueError("Maturity 't' contains NaN or infinite values.")
    if np.any(t_arr < 0.0):
        raise ValueError("Maturity 't' must be non-negative.")

    u = t_arr / params.tau
    factor1, factor2 = _ns_loadings(u)
    rates = params.beta0 + params.beta1 * factor1 + params.beta2 * factor2
    if is_scalar:
        return float(rates)
    return rates


def batch_zero_rate(
    t_matrix: np.ndarray,
    beta0: np.ndarray,
    beta1: np.ndarray,
    beta2: np.ndarray,
    tau: np.ndarray,
) -> np.ndarray:
    """Vectorized zero-rate evaluation across (N, K) maturities and (N, 1) curve params."""
    if np.any(tau <= 0.0):
        raise ValueError("All curve 'tau' values must be > 0.")
    u = np.maximum(t_matrix, 0.0) / tau
    factor1, factor2 = _ns_loadings(u)
    return beta0 + beta1 * factor1 + beta2 * factor2


def curve_summary(params: NelsonSiegelParams) -> tuple[float, float, float]:
    """Return (short_rate_3m, rate_10y, slope_10y_minus_2y)."""
    r_3m, r_2y, r_10y = zero_rate(np.array([0.25, 2.0, 10.0]), params)
    return float(r_3m), float(r_10y), float(r_10y - r_2y)
