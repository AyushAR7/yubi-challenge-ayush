"""Unit and invariant tests for benchmark curve and deterministic bond pricing."""

from __future__ import annotations

import numpy as np
import pytest

from yubi_val.curve import NelsonSiegelParams, zero_rate
from yubi_val.pricing import (
    BondSpec,
    batch_price_from_spread,
    cash_flow_schedule,
    price_from_spread,
    spread_from_price,
)


def test_zero_rate_t_zero_stability() -> None:
    curve = NelsonSiegelParams(beta0=0.055, beta1=-0.015, beta2=0.010, tau=2.0)
    z0 = zero_rate(0.0, curve)
    z_eps = zero_rate(1e-8, curve)
    assert np.isclose(z0, curve.beta0 + curve.beta1, atol=1e-12)
    assert np.isclose(z0, z_eps, atol=1e-6)


def test_par_bond_pricing_on_flat_curve() -> None:
    # Under continuous zero rate z, equivalent semi-annual par coupon is 2*(exp(z/2)-1).
    z = 0.06
    curve = NelsonSiegelParams(beta0=z, beta1=0.0, beta2=0.0, tau=2.0)
    exact_par_coupon = 2.0 * (np.exp(z / 2.0) - 1.0)
    bond_exact = BondSpec(coupon_rate=exact_par_coupon, years_to_maturity=5.0, freq=2)
    assert np.isclose(price_from_spread(bond_exact, curve, 0.0), 100.0, atol=1e-10)

    # With nominal coupon == continuous zero rate, price is still ~100.
    bond_approx = BondSpec(coupon_rate=0.06, years_to_maturity=5.0, freq=2)
    assert abs(price_from_spread(bond_approx, curve, 0.0) - 100.0) < 0.5


def test_price_strictly_decreasing_in_spread() -> None:
    curve = NelsonSiegelParams(beta0=0.065, beta1=-0.012, beta2=0.008, tau=2.2)
    bond = BondSpec(coupon_rate=0.0725, years_to_maturity=6.3, freq=2)
    spreads = np.linspace(-0.02, 0.25, 20)
    prices = [price_from_spread(bond, curve, float(s)) for s in spreads]
    assert np.all(np.diff(prices) < 0.0)


def test_at_maturity_price_equals_par() -> None:
    curve = NelsonSiegelParams(beta0=0.06, beta1=-0.01, beta2=0.005, tau=2.0)
    bond = BondSpec(coupon_rate=0.08, years_to_maturity=0.0, freq=2, face=100.0)
    assert price_from_spread(bond, curve, 0.02) == 100.0


def test_spread_price_round_trip() -> None:
    curve = NelsonSiegelParams(beta0=0.062, beta1=-0.018, beta2=0.012, tau=1.8)
    for freq in (0, 1, 2, 4):
        bond = BondSpec(coupon_rate=0.065 if freq > 0 else 0.0, years_to_maturity=4.37, freq=freq)
        for true_s in (-0.015, 0.0, 0.015, 0.08, 0.25):
            p = price_from_spread(bond, curve, true_s)
            recovered_s = spread_from_price(bond, curve, p)
            assert abs(recovered_s - true_s) < 1e-8


def test_batch_pricing_parity_with_scalar() -> None:
    rng = np.random.default_rng(7)
    n = 150
    T = rng.uniform(0.05, 30.0, size=n)
    c = rng.uniform(0.0, 0.12, size=n)
    f = rng.choice([0, 1, 2, 4], size=n)
    b0 = rng.uniform(0.03, 0.08, size=n)
    b1 = rng.uniform(-0.03, 0.02, size=n)
    b2 = rng.uniform(-0.02, 0.02, size=n)
    tau = rng.uniform(1.0, 4.0, size=n)
    s = rng.uniform(-0.01, 0.15, size=n)

    batch_prices = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s)
    scalar_prices = np.array(
        [
            price_from_spread(
                BondSpec(coupon_rate=float(c[i]), years_to_maturity=float(T[i]), freq=int(f[i])),
                NelsonSiegelParams(float(b0[i]), float(b1[i]), float(b2[i]), float(tau[i])),
                float(s[i]),
            )
            for i in range(n)
        ]
    )
    assert np.max(np.abs(batch_prices - scalar_prices)) < 1e-11


def test_edge_cases_and_clean_errors() -> None:
    curve = NelsonSiegelParams(beta0=0.05, beta1=-0.01, beta2=0.005, tau=2.0)

    # Very short (days) and very long (30y) maturities, zero-coupon, negative rates, distressed spread
    short_bond = BondSpec(coupon_rate=0.07, years_to_maturity=5.0 / 365.0, freq=2)
    assert abs(price_from_spread(short_bond, curve, 0.01) - 100.0) < 0.2

    long_bond = BondSpec(coupon_rate=0.06, years_to_maturity=30.0, freq=2)
    p_long = price_from_spread(long_bond, curve, 0.02)
    assert 40.0 < p_long < 140.0

    neg_curve = NelsonSiegelParams(beta0=-0.005, beta1=-0.005, beta2=0.0, tau=2.0)
    zcb = BondSpec(coupon_rate=0.0, years_to_maturity=3.0, freq=0)
    p_neg = price_from_spread(zcb, neg_curve, 0.0)
    assert p_neg > 100.0

    p_distressed = price_from_spread(long_bond, curve, 0.35)
    assert 0.0 < p_distressed < 30.0
    assert abs(spread_from_price(long_bond, curve, p_distressed) - 0.35) < 1e-8

    # Clean errors on invalid inputs
    with pytest.raises(ValueError):
        BondSpec(coupon_rate=0.05, years_to_maturity=-0.5, freq=2)
    with pytest.raises(ValueError):
        BondSpec(coupon_rate=np.nan, years_to_maturity=2.0, freq=2)
    with pytest.raises(ValueError):
        BondSpec(coupon_rate=0.05, years_to_maturity=np.inf, freq=2)
    with pytest.raises(ValueError):
        NelsonSiegelParams(beta0=0.05, beta1=0.0, beta2=0.0, tau=0.0)
    with pytest.raises(ValueError):
        price_from_spread(long_bond, curve, np.nan)
    with pytest.raises(ValueError):
        spread_from_price(long_bond, curve, -5.0)
    with pytest.raises(ValueError):
        spread_from_price(BondSpec(0.05, 0.0, 2), curve, 100.0)

    # Continuity across coupon boundary T = 0.5
    b_before = BondSpec(coupon_rate=0.08, years_to_maturity=0.5 + 1e-6, freq=2)
    b_exact = BondSpec(coupon_rate=0.08, years_to_maturity=0.5, freq=2)
    assert abs(price_from_spread(b_before, curve, 0.01) - price_from_spread(b_exact, curve, 0.01)) < 1e-4

    # Zero-coupon schedule has zero accrued
    _, _, accrued_zcb = cash_flow_schedule(zcb)
    assert accrued_zcb == 0.0
