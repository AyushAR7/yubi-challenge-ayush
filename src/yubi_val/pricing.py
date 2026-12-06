"""Deterministic fixed-income bond cash-flow schedule, pricing, and spread inversion.

Conventions:
- Discounting: continuous compounding with benchmark zero rate z(t) + spread s,
  P_dirty(s) = sum_i CF_i * exp(-(z(t_i) + s) * t_i).
- Accrued interest: actual/actual-style period fraction over uniform coupon spacing
  delta = 1 / freq, accrued = face * (coupon_rate / freq) * (elapsed / delta).
- Clean price: P_clean(s) = P_dirty(s) - accrued.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from yubi_val.curve import NelsonSiegelParams, batch_zero_rate, zero_rate

VALID_FREQS = (0, 1, 2, 4)


@dataclass(frozen=True)
class BondSpec:
    """Static and as-of contractual specification for a fixed-rate bond."""

    coupon_rate: float
    years_to_maturity: float
    freq: int = 2
    face: float = 100.0

    def __post_init__(self) -> None:
        for name, val in (
            ("coupon_rate", self.coupon_rate),
            ("years_to_maturity", self.years_to_maturity),
            ("face", self.face),
        ):
            if not np.isfinite(val):
                raise ValueError(f"Bond field '{name}' must be finite, got {val}.")
        if self.face <= 0.0:
            raise ValueError(f"Bond 'face' must be > 0, got {self.face}.")
        if self.years_to_maturity < 0.0:
            raise ValueError(
                f"Bond 'years_to_maturity' must be >= 0, got {self.years_to_maturity}."
            )
        if self.coupon_rate < 0.0:
            raise ValueError(
                f"Bond 'coupon_rate' must be >= 0, got {self.coupon_rate}."
            )
        if int(self.freq) not in VALID_FREQS or self.freq != int(self.freq):
            raise ValueError(
                f"Bond 'freq' must be one of {VALID_FREQS}, got {self.freq}."
            )


def cash_flow_schedule(bond: BondSpec) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (cf_times, cf_amounts, accrued_interest) for a single bond."""
    T = float(bond.years_to_maturity)
    if T == 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 0.0

    if bond.freq == 0 or bond.coupon_rate == 0.0:
        return (
            np.array([T], dtype=np.float64),
            np.array([bond.face], dtype=np.float64),
            0.0,
        )

    delta = 1.0 / bond.freq
    n_cf = int(np.floor((T - 1e-9) / delta)) + 1
    k = np.arange(n_cf - 1, -1, -1, dtype=np.float64)
    cf_times = T - k * delta

    coupon_pmt = bond.face * bond.coupon_rate / bond.freq
    cf_amounts = np.full(n_cf, coupon_pmt, dtype=np.float64)
    cf_amounts[-1] += bond.face

    first_t = float(cf_times[0])
    elapsed = max(0.0, delta - first_t)
    accrued = coupon_pmt * (elapsed / delta)
    return cf_times, cf_amounts, float(accrued)


def price_from_spread(
    bond: BondSpec,
    curve: NelsonSiegelParams,
    spread: float,
    clean: bool = True,
) -> float:
    """Compute clean or dirty bond price given a continuous credit/liquidity spread."""
    if not np.isfinite(spread):
        raise ValueError(f"Spread must be finite, got {spread}.")
    if bond.years_to_maturity == 0.0:
        return float(bond.face)

    cf_times, cf_amounts, accrued = cash_flow_schedule(bond)
    z = zero_rate(cf_times, curve)
    dirty = float(np.sum(cf_amounts * np.exp(-(z + spread) * cf_times)))
    return dirty - accrued if clean else dirty


def spread_from_price(
    bond: BondSpec,
    curve: NelsonSiegelParams,
    target_price: float,
    clean: bool = True,
    xtol: float = 1e-12,
) -> float:
    """Invert price_from_spread via Brent's method to recover spread from price."""
    if not np.isfinite(target_price):
        raise ValueError(f"Target price must be finite, got {target_price}.")
    if target_price <= 0.0:
        raise ValueError(f"Target price must be > 0, got {target_price}.")
    if bond.years_to_maturity <= 0.0:
        raise ValueError("Spread cannot be inverted at maturity (years_to_maturity == 0).")

    def objective(s: float) -> float:
        return price_from_spread(bond, curve, s, clean=clean) - target_price

    # Price is strictly decreasing in spread; search expanding brackets.
    brackets = [(-0.20, 0.50), (-0.50, 2.00), (-1.00, 5.00), (-2.00, 20.00)]
    for lo, hi in brackets:
        f_lo = objective(lo)
        f_hi = objective(hi)
        if f_lo == 0.0:
            return float(lo)
        if f_hi == 0.0:
            return float(hi)
        if f_lo > 0.0 and f_hi < 0.0:
            return float(brentq(objective, lo, hi, xtol=xtol, rtol=1e-12, maxiter=100))

    raise ValueError(
        f"Target price {target_price} is outside feasible spread range [-2.0, 20.0]."
    )


def batch_price_from_spread(
    years_to_maturity: np.ndarray,
    coupon_rate: np.ndarray,
    freq: np.ndarray,
    beta0: np.ndarray,
    beta1: np.ndarray,
    beta2: np.ndarray,
    tau: np.ndarray,
    spread: np.ndarray,
    face: float = 100.0,
    clean: bool = True,
) -> np.ndarray:
    """Vectorized bond pricing over N bonds using masked 2D cash-flow schedules."""
    T = np.asarray(years_to_maturity, dtype=np.float64)
    c = np.asarray(coupon_rate, dtype=np.float64)
    f = np.asarray(freq, dtype=np.int64)
    s = np.asarray(spread, dtype=np.float64)
    b0 = np.asarray(beta0, dtype=np.float64)
    b1 = np.asarray(beta1, dtype=np.float64)
    b2 = np.asarray(beta2, dtype=np.float64)
    tau_arr = np.asarray(tau, dtype=np.float64)

    n = T.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float64)

    for arr_name, arr in (
        ("years_to_maturity", T),
        ("coupon_rate", c),
        ("beta0", b0),
        ("beta1", b1),
        ("beta2", b2),
        ("tau", tau_arr),
        ("spread", s),
    ):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Batch input '{arr_name}' contains NaN or Inf.")
    if np.any(T < 0.0):
        raise ValueError("All 'years_to_maturity' values must be >= 0.")
    if np.any(c < 0.0):
        raise ValueError("All 'coupon_rate' values must be >= 0.")
    if not np.all(np.isin(f, VALID_FREQS)):
        raise ValueError(f"All 'freq' values must be in {VALID_FREQS}.")

    is_zero_coupon = (f == 0) | (c == 0.0)
    is_matured = T == 0.0

    # Delta is 1/freq for coupon bonds; placeholder 1.0 for zero-coupon to avoid /0.
    safe_freq = np.where(is_zero_coupon, 1, f).astype(np.float64)
    delta = 1.0 / safe_freq

    n_cf = np.where(
        is_matured,
        0,
        np.where(is_zero_coupon, 1, np.floor((T - 1e-9) / delta).astype(np.int64) + 1),
    )
    max_cf = max(1, int(np.max(n_cf)))

    # Index k = 0 corresponds to maturity (t = T), k > 0 goes backwards in delta steps.
    k_idx = np.arange(max_cf, dtype=np.float64)[None, :]  # (1, K)
    valid_mask = k_idx < n_cf[:, None]  # (N, K)

    t_mat = np.where(
        valid_mask,
        np.where(is_zero_coupon[:, None], T[:, None], T[:, None] - k_idx * delta[:, None]),
        0.0,
    )
    t_mat = np.maximum(t_mat, 0.0)

    coupon_pmt = np.where(is_zero_coupon, 0.0, face * c / safe_freq)
    cf_mat = np.where(valid_mask, coupon_pmt[:, None], 0.0)
    # Principal redemption occurs at k = 0 (at t = T) for non-matured bonds.
    cf_mat[:, 0] = np.where(~is_matured, cf_mat[:, 0] + face, 0.0)

    z_mat = batch_zero_rate(
        t_mat,
        b0[:, None],
        b1[:, None],
        b2[:, None],
        tau_arr[:, None],
    )
    disc_mat = np.where(valid_mask, np.exp(-(z_mat + s[:, None]) * t_mat), 0.0)
    dirty = np.sum(cf_mat * disc_mat, axis=1)

    if clean:
        # First remaining coupon time is T - (n_cf - 1) * delta.
        first_t = T - np.maximum(n_cf - 1, 0) * delta
        elapsed = np.where(is_zero_coupon | is_matured, 0.0, np.maximum(0.0, delta - first_t))
        accrued = np.where(is_zero_coupon | is_matured, 0.0, coupon_pmt * (elapsed / delta))
        prices = dirty - accrued
    else:
        prices = dirty

    return np.where(is_matured, face, prices)
