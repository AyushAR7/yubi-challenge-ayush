"""Invariant and calibration tests for Split CQR and Mondrian CQR."""

from __future__ import annotations

import numpy as np

from yubi_val.conformal import MondrianCQR, SplitCQR, map_spread_interval_to_price
from yubi_val.features import build_features, fit_feature_context
from yubi_val.model import SpreadQuantileModel
from yubi_val.synth_data import generate_synthetic_market


def test_cqr_invariants_and_heldout_coverage() -> None:
    ds = generate_synthetic_market(seed=21, n_rows=10000, n_bonds=400, n_days=150, n_stress=1000)
    ctx = fit_feature_context(ds.train)

    X_tr = build_features(ds.train, context=ctx)
    X_cal = build_features(ds.calibration, context=ctx, history_df=ds.train)
    X_te = build_features(
        ds.test, context=ctx, history_df=ds.train.merge(ds.calibration, how="outer")
    )

    model = SpreadQuantileModel(seed=21, n_estimators=160).fit(
        X_tr, ds.train["observed_spread"].to_numpy()
    )

    # Non-crossing across all quantiles
    all_q = model.predict_all_quantiles(X_te)
    assert np.all(np.diff(all_q, axis=1) >= -1e-12)

    q_lo_c, _, q_hi_c = model.predict_interval_components(X_cal, alpha=0.10)
    y_cal = ds.calibration["observed_spread"].to_numpy()
    dslt_cal = ds.calibration["days_since_last_trade"].to_numpy()

    mondrian = MondrianCQR(alpha=0.10, n_buckets=4, min_bucket_size=100).fit(
        q_lo_c, q_hi_c, y_cal, dslt_cal
    )

    q_lo_t, q_med_t, q_hi_t = model.predict_interval_components(X_te, alpha=0.10)
    dslt_te = ds.test["days_since_last_trade"].to_numpy()
    s_lo, s_med, s_hi = mondrian.predict_spread_interval(q_lo_t, q_med_t, q_hi_t, dslt_te)

    # Spread invariant: lower <= point <= upper
    assert np.all(s_lo <= s_med + 1e-12)
    assert np.all(s_med <= s_hi + 1e-12)

    p_lo, p_pt, p_hi = map_spread_interval_to_price(ds.test, s_lo, s_med, s_hi)

    # Price invariant: lower <= point <= upper
    assert np.all(p_lo <= p_pt + 1e-12)
    assert np.all(p_pt <= p_hi + 1e-12)

    # Held-out empirical coverage satisfies finite-sample lower bound (~90%) without over-widening
    y_test_p = ds.test["observed_price"].to_numpy()
    cov = float(np.mean((y_test_p >= p_lo) & (y_test_p <= p_hi)))
    assert 0.87 <= cov <= 0.945

    # Illiquid bucket (Q4) gets wider intervals on average than most liquid bucket (Q1)
    buckets = mondrian.assign_buckets(dslt_te)
    widths_bps = (s_hi - s_lo) * 1e4
    assert float(np.mean(widths_bps[buckets == 3])) > float(np.mean(widths_bps[buckets == 0]))


def test_tiny_calibration_bucket_fallback() -> None:
    rng = np.random.default_rng(5)
    n = 300
    q_lo = rng.normal(0.01, 0.002, size=n)
    q_hi = q_lo + 0.005
    y = q_lo + 0.0025 + rng.normal(0.0, 0.003, size=n)
    # Create a tiny bucket with only 25 points (dslt=100) and large buckets elsewhere
    dslt = np.concatenate([rng.uniform(1, 20, size=275), np.full(25, 120.0)])

    cal = MondrianCQR(alpha=0.10, n_buckets=4, min_bucket_size=100).fit(
        q_lo, q_hi, y, dslt
    )
    # At least one bucket has < 100 points and must fall back to global_q_hat
    assert any(cal.fallback_used.values())
    for b, used in cal.fallback_used.items():
        if used:
            assert cal.bucket_q_hats[b] == cal.global_q_hat


def test_split_cqr_rolling_window_respects_limit() -> None:
    rng = np.random.default_rng(9)
    n = 1000
    q_lo = np.zeros(n)
    q_hi = np.full(n, 0.01)
    # First 920 have tiny errors (inside [0, 0.01]), last 80 have huge errors (8% of 1000 < 10% alpha)
    y = np.concatenate([np.full(920, 0.005), np.full(80, 0.030)])
    dslt = rng.uniform(1, 30, size=n)

    fixed = MondrianCQR(alpha=0.10, n_buckets=2, min_bucket_size=50).fit(q_lo, q_hi, y, dslt)
    rolling = MondrianCQR(
        alpha=0.10, n_buckets=2, min_bucket_size=50, rolling_window=200
    ).fit(q_lo, q_hi, y, dslt)
    assert rolling.global_q_hat > fixed.global_q_hat

    split_cqr = SplitCQR(alpha=0.10).fit(q_lo, q_hi, y)
    assert np.isclose(split_cqr.q_hat, fixed.global_q_hat)
