"""Leakage and category-robustness tests for point-in-time feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yubi_val.features import build_features, fit_feature_context
from yubi_val.synth_data import generate_synthetic_market


def test_no_future_leakage_in_features() -> None:
    """Shuffling or corrupting future rows must leave past features bitwise identical."""
    ds = generate_synthetic_market(seed=11, n_rows=4000, n_bonds=200, n_days=80, n_stress=400)
    full = ds.full_timeline.copy()
    ctx = fit_feature_context(ds.train)

    X_orig = build_features(full, context=ctx)

    cutoff_day = int(full["day_idx"].median())
    past_mask = full["day_idx"] <= cutoff_day

    # Corrupt all future spreads and maturities violently
    rng = np.random.default_rng(999)
    perturbed = full.copy()
    future_mask = perturbed["day_idx"] > cutoff_day
    perturbed.loc[future_mask, "observed_spread"] = rng.uniform(0.20, 0.90, size=int(future_mask.sum()))
    perturbed.loc[future_mask, "years_to_maturity"] = rng.uniform(0.5, 30.0, size=int(future_mask.sum()))
    # Also shuffle future rows
    past_df = perturbed[past_mask]
    future_df = perturbed[future_mask].sample(frac=1.0, random_state=123)
    recombined = pd.concat([past_df, future_df], ignore_index=True)

    X_pert = build_features(recombined, context=ctx)
    X_past_orig = X_orig.loc[past_mask].reset_index(drop=True)
    X_past_pert = X_pert.iloc[: len(past_df)].reset_index(drop=True)

    pd.testing.assert_frame_equal(X_past_orig, X_past_pert, check_exact=True)


def test_unseen_categories_and_missing_fields_handled() -> None:
    ds = generate_synthetic_market(seed=13, n_rows=2000, n_bonds=150, n_days=60, n_stress=200)
    ctx = fit_feature_context(ds.train)

    unseen = ds.test.iloc[:20].copy()
    unseen["rating"] = "CCC-"
    unseen["sector"] = "SpaceMining"
    unseen["seniority"] = "Mezzanine"

    X_unseen = build_features(unseen, context=ctx, history_df=ds.train)
    assert X_unseen.shape[0] == 20
    assert (X_unseen["rating_ord"] == -1.0).all()
    assert (X_unseen["sector_code"] == -1.0).all()
    assert np.all(np.isfinite(X_unseen.to_numpy()))

    bad = unseen.drop(columns=["coupon_rate"])
    with pytest.raises(ValueError):
        build_features(bad, context=ctx)
