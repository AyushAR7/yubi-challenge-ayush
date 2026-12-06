"""Evaluation metrics, baselines, ablations, stress checks, latency benchmarks, and plots."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from yubi_val.conformal import MondrianCQR, SplitCQR, map_spread_interval_to_price
from yubi_val.curve import NelsonSiegelParams
from yubi_val.features import FeatureContext, build_features, fit_feature_context
from yubi_val.model import (
    LastTradeBaseline,
    MatrixPricingBaseline,
    PlainPriceXGBBaseline,
    SpreadQuantileModel,
)
from yubi_val.pricing import BondSpec, price_from_spread
from yubi_val.synth_data import RATINGS, SyntheticMarketDatasets


def winkler_score(
    y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float
) -> float:
    """Mean Winkler interval score (lower is better; rewards sharpness + coverage)."""
    width = hi - lo
    below = np.maximum(lo - y_true, 0.0)
    above = np.maximum(y_true - hi, 0.0)
    score = width + (2.0 / alpha) * (below + above)
    return float(np.mean(score))


def interval_metrics(
    y_price: np.ndarray,
    p_lo: np.ndarray,
    p_pt: np.ndarray,
    p_hi: np.ndarray,
    alpha: float,
    y_spread: np.ndarray | None = None,
    s_lo: np.ndarray | None = None,
    s_pt: np.ndarray | None = None,
    s_hi: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute point accuracy, empirical coverage, sharpness, and Winkler score."""
    err = p_pt - y_price
    mae_p = float(np.mean(np.abs(err)))
    rmse_p = float(np.sqrt(np.mean(err ** 2)))
    cov = float(np.mean((y_price >= p_lo) & (y_price <= p_hi)))
    width_p = float(np.mean(p_hi - p_lo))
    wink = winkler_score(y_price, p_lo, p_hi, alpha)

    out: dict[str, float] = {
        "mae_price": mae_p,
        "rmse_price": rmse_p,
        "coverage": cov,
        "mean_width_price": width_p,
        "winkler_score": wink,
    }
    if y_spread is not None and s_pt is not None:
        out["mae_spread_bps"] = float(np.mean(np.abs(s_pt - y_spread)) * 1e4)
    if s_lo is not None and s_hi is not None:
        out["mean_width_bps"] = float(np.mean(s_hi - s_lo) * 1e4)
    return out


def point_metrics(y_price: np.ndarray, p_pt: np.ndarray, y_spread: np.ndarray | None = None, s_pt: np.ndarray | None = None) -> dict[str, float]:
    err = p_pt - y_price
    out = {
        "mae_price": float(np.mean(np.abs(err))),
        "rmse_price": float(np.sqrt(np.mean(err ** 2))),
    }
    if y_spread is not None and s_pt is not None:
        out["mae_spread_bps"] = float(np.mean(np.abs(s_pt - y_spread)) * 1e4)
    return out


def _stratified_metrics(
    df: pd.DataFrame,
    p_lo: np.ndarray,
    p_pt: np.ndarray,
    p_hi: np.ndarray,
    s_lo: np.ndarray,
    s_hi: np.ndarray,
    liq_buckets: np.ndarray,
    alpha: float = 0.10,
) -> dict[str, dict[str, dict[str, float]]]:
    y_p = df["observed_price"].to_numpy(dtype=np.float64)
    y_s = df["observed_spread"].to_numpy(dtype=np.float64)

    liq_labels = {0: "Q1 (Most Liquid)", 1: "Q2", 2: "Q3", 3: "Q4 (Least Liquid)"}
    by_liq: dict[str, dict[str, float]] = {}
    for b in sorted(liq_labels):
        m = liq_buckets == b
        if np.any(m):
            by_liq[liq_labels[b]] = {
                "count": int(np.sum(m)),
                "coverage": float(np.mean((y_p[m] >= p_lo[m]) & (y_p[m] <= p_hi[m]))),
                "mean_width_price": float(np.mean(p_hi[m] - p_lo[m])),
                "mean_width_bps": float(np.mean(s_hi[m] - s_lo[m]) * 1e4),
                "winkler_score": winkler_score(y_p[m], p_lo[m], p_hi[m], alpha),
            }

    by_rating: dict[str, dict[str, float]] = {}
    ratings = df["rating"].to_numpy()
    for r in RATINGS:
        m = ratings == r
        if np.any(m):
            by_rating[r] = {
                "count": int(np.sum(m)),
                "coverage": float(np.mean((y_p[m] >= p_lo[m]) & (y_p[m] <= p_hi[m]))),
                "mean_width_price": float(np.mean(p_hi[m] - p_lo[m])),
                "mae_spread_bps": float(np.mean(np.abs(y_s[m] - 0.5 * (s_lo[m] + s_hi[m]))) * 1e4),
            }

    T = df["years_to_maturity"].to_numpy(dtype=np.float64)
    mat_groups = [
        ("0-3y", (T >= 0.0) & (T < 3.0)),
        ("3-7y", (T >= 3.0) & (T < 7.0)),
        ("7-15y", (T >= 7.0) & (T < 15.0)),
        ("15y+", T >= 15.0),
    ]
    by_mat: dict[str, dict[str, float]] = {}
    for label, m in mat_groups:
        if np.any(m):
            by_mat[label] = {
                "count": int(np.sum(m)),
                "coverage": float(np.mean((y_p[m] >= p_lo[m]) & (y_p[m] <= p_hi[m]))),
                "mean_width_price": float(np.mean(p_hi[m] - p_lo[m])),
            }

    return {
        "by_liquidity_bucket": by_liq,
        "by_rating": by_rating,
        "by_maturity_bucket": by_mat,
    }


def _causal_online_rolling_mondrian(
    df_stream: pd.DataFrame,
    q_lo: np.ndarray,
    q_med: np.ndarray,
    q_hi: np.ndarray,
    df_seed_cal: pd.DataFrame,
    q_lo_seed: np.ndarray,
    q_hi_seed: np.ndarray,
    alpha: float = 0.10,
    window_rows: int = 500,
    aci_gamma: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Causal rolling Mondrian CQR with Adaptive Conformal Inference (ACI) under shift."""
    days = df_stream["day_idx"].to_numpy(dtype=np.int64)
    unique_days = np.unique(days)

    hist_q_lo = list(q_lo_seed[-window_rows:])
    hist_q_hi = list(q_hi_seed[-window_rows:])
    hist_y = list(df_seed_cal["observed_spread"].to_numpy(dtype=np.float64)[-window_rows:])
    hist_dslt = list(df_seed_cal["days_since_last_trade"].to_numpy(dtype=np.float64)[-window_rows:])

    out_s_lo = np.empty_like(q_lo)
    out_s_med = q_med.copy()
    out_s_hi = np.empty_like(q_hi)

    dslt_stream = df_stream["days_since_last_trade"].to_numpy(dtype=np.float64)
    y_stream = df_stream["observed_spread"].to_numpy(dtype=np.float64)
    alpha_t = float(alpha)

    for d in unique_days:
        mask = days == d
        cal = MondrianCQR(alpha=alpha_t, n_buckets=4, min_bucket_size=60)
        cal.fit(
            np.asarray(hist_q_lo[-window_rows:]),
            np.asarray(hist_q_hi[-window_rows:]),
            np.asarray(hist_y[-window_rows:]),
            np.asarray(hist_dslt[-window_rows:]),
        )
        s_l, _, s_h = cal.predict_spread_interval(
            q_lo[mask], q_med[mask], q_hi[mask], dslt_stream[mask]
        )
        out_s_lo[mask] = s_l
        out_s_hi[mask] = s_h

        # Causal ACI step: update target miscoverage alpha_t from realized day-d error
        day_err = 1.0 - float(np.mean((y_stream[mask] >= s_l) & (y_stream[mask] <= s_h)))
        alpha_t = float(np.clip(alpha_t + aci_gamma * (alpha - day_err), 0.005, 0.45))

        # Append observed day AFTER predicting day d (strictly causal)
        hist_q_lo.extend(q_lo[mask].tolist())
        hist_q_hi.extend(q_hi[mask].tolist())
        hist_y.extend(y_stream[mask].tolist())
        hist_dslt.extend(dslt_stream[mask].tolist())

    return map_spread_interval_to_price(df_stream, out_s_lo, out_s_med, out_s_hi)


def _generate_plots(metrics: dict[str, Any], reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25})

    # 1. Calibration curve (nominal vs empirical coverage across 80/90/95%)
    nominals = [0.80, 0.90, 0.95]
    uncal_cov = [metrics["test"]["calibration_curve"][str(int(n * 100))]["uncalibrated"] for n in nominals]
    glob_cov = [metrics["test"]["calibration_curve"][str(int(n * 100))]["global_cqr"] for n in nominals]
    mond_cov = [metrics["test"]["calibration_curve"][str(int(n * 100))]["mondrian_cqr"] for n in nominals]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot([0.78, 0.97], [0.78, 0.97], "k--", lw=1.2, label="Ideal (y = x)")
    ax.plot(nominals, uncal_cov, "o-", label="Uncalibrated Spread XGB")
    ax.plot(nominals, glob_cov, "s-", label="Global Split CQR")
    ax.plot(nominals, mond_cov, "^-", lw=2.0, label="Mondrian CQR (Ours)")
    ax.set_xlabel("Nominal Coverage (1 - alpha)")
    ax.set_ylabel("Empirical Coverage (Test Set)")
    ax.set_title("Calibration Curve Across Nominal Levels")
    ax.set_xlim(0.78, 0.97)
    ax.set_ylim(0.72, 0.98)
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.savefig(reports_dir / "calibration_curve.png")
    plt.close(fig)

    # 2. Coverage by liquidity bucket (Global CQR vs Mondrian CQR vs Uncalibrated)
    liq_names = list(metrics["test"]["stratified_mondrian_90"]["by_liquidity_bucket"].keys())
    mond_liq = [metrics["test"]["stratified_mondrian_90"]["by_liquidity_bucket"][k]["coverage"] for k in liq_names]
    glob_liq = [metrics["test"]["stratified_global_90"]["by_liquidity_bucket"][k]["coverage"] for k in liq_names]
    uncal_liq = [metrics["test"]["stratified_uncal_90"]["by_liquidity_bucket"][k]["coverage"] for k in liq_names]

    x = np.arange(len(liq_names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.bar(x - w, uncal_liq, width=w, label="Uncalibrated XGB")
    ax.bar(x, glob_liq, width=w, label="Global Split CQR")
    ax.bar(x + w, mond_liq, width=w, label="Mondrian CQR (Ours)")
    ax.axhline(0.90, color="black", linestyle="--", lw=1.2, label="90% Target")
    ax.set_xticks(x)
    ax.set_xticklabels(liq_names, rotation=10)
    ax.set_ylabel("Empirical Coverage")
    ax.set_ylim(0.65, 1.0)
    ax.set_title("90% Interval Coverage by Liquidity Bucket (Test Set)")
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(reports_dir / "coverage_by_liquidity.png")
    plt.close(fig)

    # 3. Interval width vs liquidity
    widths_price = [metrics["test"]["stratified_mondrian_90"]["by_liquidity_bucket"][k]["mean_width_price"] for k in liq_names]
    widths_bps = [metrics["test"]["stratified_mondrian_90"]["by_liquidity_bucket"][k]["mean_width_bps"] for k in liq_names]

    fig, ax1 = plt.subplots(figsize=(7.0, 4.4))
    b1 = ax1.bar(x - 0.16, widths_price, width=0.32, color="#2b6cb0", label="Price Width ($)")
    ax1.set_ylabel("Mean 90% Interval Width (Price Points)", color="#2b6cb0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(liq_names, rotation=10)
    ax2 = ax1.twinx()
    b2 = ax2.bar(x + 0.16, widths_bps, width=0.32, color="#dd6b20", label="Spread Width (bps)")
    ax2.set_ylabel("Mean 90% Interval Width (bps)", color="#dd6b20")
    ax2.grid(False)
    ax1.legend([b1, b2], ["Price Width ($)", "Spread Width (bps)"], loc="upper left", frameon=True)
    ax1.set_title("Mondrian CQR Uncertainty Widens Monotonically for Illiquid Bonds")
    fig.tight_layout()
    fig.savefig(reports_dir / "width_vs_liquidity.png")
    plt.close(fig)


def run_full_evaluation(
    datasets: SyntheticMarketDatasets,
    seed: int = 42,
    reports_dir: Path | str = "reports",
) -> dict[str, Any]:
    """Train models, calibrate CQR variants, evaluate benchmarks/stress, and write reports."""
    t_start = time.perf_counter()
    reports_path = Path(reports_dir)
    reports_path.mkdir(parents=True, exist_ok=True)

    # 1. Leak-free feature engineering
    t0 = time.perf_counter()
    ctx: FeatureContext = fit_feature_context(datasets.train)
    X_train = build_features(datasets.train, context=ctx)
    X_cal = build_features(datasets.calibration, context=ctx, history_df=datasets.train)
    hist_tr_cal = pd.concat([datasets.train, datasets.calibration], ignore_index=True)
    X_test = build_features(datasets.test, context=ctx, history_df=hist_tr_cal)
    hist_all = pd.concat([hist_tr_cal, datasets.test], ignore_index=True)
    X_stress = build_features(datasets.stress, context=ctx, history_df=hist_all)
    X_heavy = build_features(datasets.heavy_tail, context=ctx, history_df=hist_all)
    X_unseen = build_features(datasets.unseen_issues, context=ctx, history_df=hist_all)
    feature_build_s = time.perf_counter() - t0

    # 2. Fit main structural quantile model + baselines
    t0 = time.perf_counter()
    y_train_spread = datasets.train["observed_spread"].to_numpy(dtype=np.float64)
    y_train_price = datasets.train["observed_price"].to_numpy(dtype=np.float64)

    spread_model = SpreadQuantileModel(seed=seed).fit(X_train, y_train_spread)
    last_trade_base = LastTradeBaseline().fit(datasets.train)
    matrix_base = MatrixPricingBaseline().fit(datasets.train)
    plain_xgb_base = PlainPriceXGBBaseline(seed=seed).fit(X_train, y_train_price)
    train_s = time.perf_counter() - t0

    # 3. Calibrate Global Split CQR, Mondrian CQR (at 80/90/95%), and Rolling CQR
    t0 = time.perf_counter()
    y_cal_spread = datasets.calibration["observed_spread"].to_numpy(dtype=np.float64)
    dslt_cal = datasets.calibration["days_since_last_trade"].to_numpy(dtype=np.float64)

    cal_preds_90 = spread_model.predict_interval_components(X_cal, alpha=0.10)
    cal_preds_80 = spread_model.predict_interval_components(X_cal, alpha=0.20)
    cal_preds_95 = spread_model.predict_interval_components(X_cal, alpha=0.05)

    global_90 = SplitCQR(alpha=0.10).fit(cal_preds_90[0], cal_preds_90[2], y_cal_spread)
    global_80 = SplitCQR(alpha=0.20).fit(cal_preds_80[0], cal_preds_80[2], y_cal_spread)
    global_95 = SplitCQR(alpha=0.05).fit(cal_preds_95[0], cal_preds_95[2], y_cal_spread)

    mondrian_90 = MondrianCQR(alpha=0.10, n_buckets=4, min_bucket_size=100).fit(
        cal_preds_90[0], cal_preds_90[2], y_cal_spread, dslt_cal
    )
    mondrian_80 = MondrianCQR(alpha=0.20, n_buckets=4, min_bucket_size=100).fit(
        cal_preds_80[0], cal_preds_80[2], y_cal_spread, dslt_cal
    )
    mondrian_95 = MondrianCQR(alpha=0.05, n_buckets=4, min_bucket_size=100).fit(
        cal_preds_95[0], cal_preds_95[2], y_cal_spread, dslt_cal
    )
    rolling_recent_90 = MondrianCQR(
        alpha=0.10, n_buckets=4, min_bucket_size=100, rolling_window=2000
    ).fit(cal_preds_90[0], cal_preds_90[2], y_cal_spread, dslt_cal)
    calibration_s = time.perf_counter() - t0

    # Helper to evaluate one split completely
    def eval_split(df_split: pd.DataFrame, X_split: pd.DataFrame, include_stratified: bool = False) -> dict[str, Any]:
        y_p = df_split["observed_price"].to_numpy(dtype=np.float64)
        y_s = df_split["observed_spread"].to_numpy(dtype=np.float64)
        dslt = df_split["days_since_last_trade"].to_numpy(dtype=np.float64)

        # Baselines
        lt_p = last_trade_base.predict_price(df_split)
        mat_s = matrix_base.predict_spread(df_split)
        mat_p = matrix_base.predict_price(df_split)
        plain_lo, plain_pt, plain_hi = plain_xgb_base.predict_price_interval(X_split)

        # 90% Spread XGB Uncalibrated, Global CQR, Mondrian CQR, Rolling Recent Mondrian
        u_lo, u_med, u_hi = spread_model.predict_interval_components(X_split, alpha=0.10)
        up_lo, up_pt, up_hi = map_spread_interval_to_price(df_split, u_lo, u_med, u_hi)

        gs_lo, gs_med, gs_hi = global_90.predict_spread_interval(u_lo, u_med, u_hi)
        gp_lo, gp_pt, gp_hi = map_spread_interval_to_price(df_split, gs_lo, gs_med, gs_hi)

        ms_lo, ms_med, ms_hi = mondrian_90.predict_spread_interval(u_lo, u_med, u_hi, dslt)
        mp_lo, mp_pt, mp_hi = map_spread_interval_to_price(df_split, ms_lo, ms_med, ms_hi)

        rs_lo, rs_med, rs_hi = rolling_recent_90.predict_spread_interval(u_lo, u_med, u_hi, dslt)
        rp_lo, rp_pt, rp_hi = map_spread_interval_to_price(df_split, rs_lo, rs_med, rs_hi)

        res: dict[str, Any] = {
            "n_rows": int(len(df_split)),
            "baselines": {
                "last_trade": point_metrics(y_p, lt_p),
                "matrix_pricing": point_metrics(y_p, mat_p, y_s, mat_s),
                "plain_price_xgb_90": interval_metrics(y_p, plain_lo, plain_pt, plain_hi, alpha=0.10),
            },
            "ablations_90": {
                "uncalibrated_spread_xgb": interval_metrics(y_p, up_lo, up_pt, up_hi, 0.10, y_s, u_lo, u_med, u_hi),
                "global_cqr": interval_metrics(y_p, gp_lo, gp_pt, gp_hi, 0.10, y_s, gs_lo, gs_med, gs_hi),
                "mondrian_cqr": interval_metrics(y_p, mp_lo, mp_pt, mp_hi, 0.10, y_s, ms_lo, ms_med, ms_hi),
                "rolling_recent_mondrian_cqr": interval_metrics(y_p, rp_lo, rp_pt, rp_hi, 0.10, y_s, rs_lo, rs_med, rs_hi),
            },
        }

        # Calibration curve at 80/90/95%
        u80_lo, u80_med, u80_hi = spread_model.predict_interval_components(X_split, alpha=0.20)
        up80_lo, _, up80_hi = map_spread_interval_to_price(df_split, u80_lo, u80_med, u80_hi)
        gs80_lo, gs80_med, gs80_hi = global_80.predict_spread_interval(u80_lo, u80_med, u80_hi)
        gp80_lo, _, gp80_hi = map_spread_interval_to_price(df_split, gs80_lo, gs80_med, gs80_hi)
        ms80_lo, ms80_med, ms80_hi = mondrian_80.predict_spread_interval(u80_lo, u80_med, u80_hi, dslt)
        mp80_lo, _, mp80_hi = map_spread_interval_to_price(df_split, ms80_lo, ms80_med, ms80_hi)

        u95_lo, u95_med, u95_hi = spread_model.predict_interval_components(X_split, alpha=0.05)
        up95_lo, _, up95_hi = map_spread_interval_to_price(df_split, u95_lo, u95_med, u95_hi)
        gs95_lo, gs95_med, gs95_hi = global_95.predict_spread_interval(u95_lo, u95_med, u95_hi)
        gp95_lo, _, gp95_hi = map_spread_interval_to_price(df_split, gs95_lo, gs95_med, gs95_hi)
        ms95_lo, ms95_med, ms95_hi = mondrian_95.predict_spread_interval(u95_lo, u95_med, u95_hi, dslt)
        mp95_lo, _, mp95_hi = map_spread_interval_to_price(df_split, ms95_lo, ms95_med, ms95_hi)

        res["calibration_curve"] = {
            "80": {
                "uncalibrated": float(np.mean((y_p >= up80_lo) & (y_p <= up80_hi))),
                "global_cqr": float(np.mean((y_p >= gp80_lo) & (y_p <= gp80_hi))),
                "mondrian_cqr": float(np.mean((y_p >= mp80_lo) & (y_p <= mp80_hi))),
            },
            "90": {
                "uncalibrated": float(np.mean((y_p >= up_lo) & (y_p <= up_hi))),
                "global_cqr": float(np.mean((y_p >= gp_lo) & (y_p <= gp_hi))),
                "mondrian_cqr": float(np.mean((y_p >= mp_lo) & (y_p <= mp_hi))),
            },
            "95": {
                "uncalibrated": float(np.mean((y_p >= up95_lo) & (y_p <= up95_hi))),
                "global_cqr": float(np.mean((y_p >= gp95_lo) & (y_p <= gp95_hi))),
                "mondrian_cqr": float(np.mean((y_p >= mp95_lo) & (y_p <= mp95_hi))),
            },
        }

        if include_stratified:
            buckets = mondrian_90.assign_buckets(dslt)
            res["stratified_mondrian_90"] = _stratified_metrics(
                df_split, mp_lo, mp_pt, mp_hi, ms_lo, ms_hi, buckets, alpha=0.10
            )
            res["stratified_global_90"] = _stratified_metrics(
                df_split, gp_lo, gp_pt, gp_hi, gs_lo, gs_hi, buckets, alpha=0.10
            )
            res["stratified_uncal_90"] = _stratified_metrics(
                df_split, up_lo, up_pt, up_hi, u_lo, u_hi, buckets, alpha=0.10
            )

        return res

    t0 = time.perf_counter()
    test_metrics = eval_split(datasets.test, X_test, include_stratified=True)
    stress_metrics = eval_split(datasets.stress, X_stress, include_stratified=False)
    heavy_metrics = eval_split(datasets.heavy_tail, X_heavy, include_stratified=False)
    unseen_metrics = eval_split(datasets.unseen_issues, X_unseen, include_stratified=False)

    # Causal online rolling Mondrian + ACI recalibration across the rate-shock stress stream
    st_lo, st_med, st_hi = spread_model.predict_interval_components(X_stress, alpha=0.10)
    online_p_lo, online_p_pt, online_p_hi = _causal_online_rolling_mondrian(
        df_stream=datasets.stress,
        q_lo=st_lo,
        q_med=st_med,
        q_hi=st_hi,
        df_seed_cal=datasets.calibration,
        q_lo_seed=cal_preds_90[0],
        q_hi_seed=cal_preds_90[2],
        alpha=0.10,
        window_rows=500,
        aci_gamma=0.05,
    )
    stress_metrics["online_rolling_mondrian_90"] = interval_metrics(
        datasets.stress["observed_price"].to_numpy(dtype=np.float64),
        online_p_lo,
        online_p_pt,
        online_p_hi,
        alpha=0.10,
    )
    eval_s = time.perf_counter() - t0

    # 4. Low-latency single-bond inference (DMatrix-free inplace_predict) & batch throughput
    single_times_ms: list[float] = []
    n_lat = min(200, len(X_test))
    X_test_f32 = X_test.to_numpy(dtype=np.float32)
    anchors_test = X_test["comp_spread_mean"].to_numpy(dtype=np.float64)
    test_coupons = datasets.test["coupon_rate"].to_numpy(dtype=np.float64)
    test_mats = datasets.test["years_to_maturity"].to_numpy(dtype=np.float64)
    test_freqs = datasets.test["freq"].to_numpy(dtype=np.int64)
    test_b0 = datasets.test["beta0"].to_numpy(dtype=np.float64)
    test_b1 = datasets.test["beta1"].to_numpy(dtype=np.float64)
    test_b2 = datasets.test["beta2"].to_numpy(dtype=np.float64)
    test_tau = datasets.test["tau"].to_numpy(dtype=np.float64)
    test_dslt = datasets.test["days_since_last_trade"].to_numpy(dtype=np.float64)

    for i in range(n_lat):
        x_row = X_test_f32[i : i + 1]
        anchor_val = float(anchors_test[i])
        bond = BondSpec(
            coupon_rate=float(test_coupons[i]),
            years_to_maturity=float(test_mats[i]),
            freq=int(test_freqs[i]),
        )
        curve = NelsonSiegelParams(
            beta0=float(test_b0[i]),
            beta1=float(test_b1[i]),
            beta2=float(test_b2[i]),
            tau=float(test_tau[i]),
        )
        dslt_val = np.array([test_dslt[i]], dtype=np.float64)
        ts = time.perf_counter()
        ql, qm, qh = spread_model.predict_single_interval_components(x_row, anchor_val, alpha=0.10)
        sl, sm, sh = mondrian_90.predict_spread_interval(
            np.array([ql]), np.array([qm]), np.array([qh]), dslt_val
        )
        _ = (
            price_from_spread(bond, curve, float(sh[0])),
            price_from_spread(bond, curve, float(sm[0])),
            price_from_spread(bond, curve, float(sl[0])),
        )
        single_times_ms.append((time.perf_counter() - ts) * 1000.0)

    n_batch = len(X_test)
    dslt_test = datasets.test["days_since_last_trade"].to_numpy(dtype=np.float64)
    ts_batch = time.perf_counter()
    b_ql, b_qm, b_qh = spread_model.predict_interval_components(X_test, alpha=0.10)
    b_sl, b_sm, b_sh = mondrian_90.predict_spread_interval(b_ql, b_qm, b_qh, dslt_test)
    _ = map_spread_interval_to_price(datasets.test, b_sl, b_sm, b_sh)
    batch_s = max(time.perf_counter() - ts_batch, 1e-9)

    total_run_s = time.perf_counter() - t_start

    metrics: dict[str, Any] = {
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "seed": int(seed),
            "row_counts": {
                "train": int(len(datasets.train)),
                "calibration": int(len(datasets.calibration)),
                "test": int(len(datasets.test)),
                "stress": int(len(datasets.stress)),
                "heavy_tail": int(len(datasets.heavy_tail)),
                "unseen_issues": int(len(datasets.unseen_issues)),
            },
        },
        "conformal_diagnostics": {
            "global_q_hat_90_bps": float(global_90.q_hat * 1e4),
            "mondrian_bucket_edges_days": [float(e) for e in mondrian_90.bucket_edges],
            "mondrian_bucket_q_hats_90_bps": {
                str(k): float(v * 1e4) for k, v in mondrian_90.bucket_q_hats.items()
            },
            "mondrian_bucket_counts": mondrian_90.bucket_counts,
            "mondrian_fallback_used": mondrian_90.fallback_used,
        },
        "test": test_metrics,
        "stress": stress_metrics,
        "heavy_tail": heavy_metrics,
        "unseen_issues": unseen_metrics,
        "performance": {
            "feature_build_s": round(feature_build_s, 3),
            "train_s": round(train_s, 3),
            "calibration_s": round(calibration_s, 3),
            "eval_s": round(eval_s, 3),
            "total_eval_pipeline_s": round(total_run_s, 3),
            "single_bond_latency_ms": {
                "p50": round(float(np.percentile(single_times_ms, 50)), 3),
                "p95": round(float(np.percentile(single_times_ms, 95)), 3),
                "p99": round(float(np.percentile(single_times_ms, 99)), 3),
            },
            "batch_throughput_bonds_per_sec": round(float(n_batch / batch_s), 1),
        },
    }

    _generate_plots(metrics, reports_path)
    with open(reports_path / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics
