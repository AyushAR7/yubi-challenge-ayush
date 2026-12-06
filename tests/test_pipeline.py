"""End-to-end determinism and CLI smoke tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from yubi_val.cli import main as cli_main
from yubi_val.conformal import MondrianCQR, map_spread_interval_to_price
from yubi_val.features import build_features, fit_feature_context
from yubi_val.model import SpreadQuantileModel
from yubi_val.synth_data import generate_synthetic_market


def test_pipeline_determinism_same_seed() -> None:
    def run_once(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ds = generate_synthetic_market(seed=seed, n_rows=3000, n_bonds=150, n_days=60, n_stress=300)
        ctx = fit_feature_context(ds.train)
        X_tr = build_features(ds.train, context=ctx)
        X_cal = build_features(ds.calibration, context=ctx, history_df=ds.train)
        X_te = build_features(ds.test, context=ctx, history_df=ds.calibration)

        model = SpreadQuantileModel(seed=seed, n_estimators=60).fit(
            X_tr, ds.train["observed_spread"].to_numpy()
        )
        ql_c, _, qh_c = model.predict_interval_components(X_cal, alpha=0.10)
        cal = MondrianCQR(alpha=0.10, n_buckets=4, min_bucket_size=50).fit(
            ql_c,
            qh_c,
            ds.calibration["observed_spread"].to_numpy(),
            ds.calibration["days_since_last_trade"].to_numpy(),
        )
        ql_t, qm_t, qh_t = model.predict_interval_components(X_te, alpha=0.10)
        sl, sm, sh = cal.predict_spread_interval(
            ql_t, qm_t, qh_t, ds.test["days_since_last_trade"].to_numpy()
        )
        return map_spread_interval_to_price(ds.test, sl, sm, sh)

    a_lo, a_pt, a_hi = run_once(77)
    b_lo, b_pt, b_hi = run_once(77)
    assert np.array_equal(a_lo, b_lo)
    assert np.array_equal(a_pt, b_pt)
    assert np.array_equal(a_hi, b_hi)


def test_cli_run_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    rep_dir = tmp_path / "reports"
    rc = cli_main(
        [
            "run",
            "--seed",
            "42",
            "--n",
            "4000",
            "--data-dir",
            str(data_dir),
            "--reports-dir",
            str(rep_dir),
        ]
    )
    assert rc == 0
    assert (rep_dir / "metrics.json").exists()
    assert (rep_dir / "calibration_curve.png").exists()
    assert (rep_dir / "coverage_by_liquidity.png").exists()
    assert (rep_dir / "width_vs_liquidity.png").exists()

    with open(rep_dir / "metrics.json", encoding="utf-8") as f:
        metrics = json.load(f)
    assert "test" in metrics and "stress" in metrics and "unseen_issues" in metrics and "performance" in metrics


def test_unseen_issues_disjoint_from_train() -> None:
    ds = generate_synthetic_market(seed=42, n_rows=3000, n_bonds=150, n_days=60, n_stress=300)
    train_ids = set(ds.train["bond_id"].unique())
    cal_ids = set(ds.calibration["bond_id"].unique())
    unseen_ids = set(ds.unseen_issues["bond_id"].unique())
    assert len(unseen_ids) > 0
    assert train_ids.isdisjoint(unseen_ids)
    assert cal_ids.isdisjoint(unseen_ids)
