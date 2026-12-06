"""Leak-free point-in-time feature engineering with causal comparables search."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

RATING_MAP = {"AAA": 0, "AA": 1, "A": 2, "BBB": 3, "BB": 4, "B": 5}
SECTOR_MAP = {
    "Financials": 0,
    "Industrials": 1,
    "Utilities": 2,
    "Energy": 3,
    "Tech": 4,
    "Healthcare": 5,
}
SENIORITY_MAP = {"Secured": 0, "Senior Unsecured": 1, "Subordinated": 2}

FEATURE_COLUMNS = [
    "coupon_rate",
    "years_to_maturity",
    "freq",
    "rating_ord",
    "sector_code",
    "seniority_code",
    "log_issue_size",
    "callable",
    "days_since_last_trade",
    "log_days_since_last_trade",
    "trades_30d",
    "curve_level_3m",
    "curve_level_10y",
    "curve_slope",
    "sector_spread_idx",
    "comp_spread_mean",
    "comp_spread_std",
    "comp_count",
]


@dataclass(frozen=True)
class FeatureContext:
    """Training-derived defaults for unseen categories or cold-start comparables."""

    default_spread: float


def fit_feature_context(train_df: pd.DataFrame) -> FeatureContext:
    """Compute fallback spread statistic from training set only."""
    return FeatureContext(default_spread=float(train_df["observed_spread"].median()))


def _safe_encode(series: pd.Series, mapping: dict[str, int], unknown: int = -1) -> np.ndarray:
    return series.map(mapping).fillna(unknown).to_numpy(dtype=np.float64)


def _compute_causal_comparables(
    target_df: pd.DataFrame,
    history_df: pd.DataFrame | None,
    default_spread: float,
    k_comparables: int = 5,
    window_days: int = 30,
    max_comp_days_since_trade: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute k-nearest liquid comparable spreads strictly from days < query_day.

    To guarantee zero future leakage, day `d` queries only ever inspect a rolling
    buffer containing observations from `[d - window_days, d - 1]`.
    """
    n = len(target_df)
    comp_mean = np.full(n, default_spread, dtype=np.float64)
    comp_std = np.zeros(n, dtype=np.float64)
    comp_count = np.zeros(n, dtype=np.float64)
    if n == 0:
        return comp_mean, comp_std, comp_count

    # Prepare normalized target arrays sorted chronologically while remembering original index.
    t_days = target_df["day_idx"].to_numpy(dtype=np.int64)
    t_rat = _safe_encode(target_df["rating"], RATING_MAP)
    t_sec = _safe_encode(target_df["sector"], SECTOR_MAP)
    t_mat = target_df["years_to_maturity"].to_numpy(dtype=np.float64)
    t_dslt = target_df["days_since_last_trade"].to_numpy(dtype=np.float64)
    t_spread = (
        target_df["observed_spread"].to_numpy(dtype=np.float64)
        if "observed_spread" in target_df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    # Combine history + target events into a chronological stream tagged by is_target.
    events_day: list[np.ndarray] = []
    events_rat: list[np.ndarray] = []
    events_sec: list[np.ndarray] = []
    events_mat: list[np.ndarray] = []
    events_dslt: list[np.ndarray] = []
    events_spread: list[np.ndarray] = []
    events_orig_idx: list[np.ndarray] = []

    if history_df is not None and len(history_df) > 0:
        events_day.append(history_df["day_idx"].to_numpy(dtype=np.int64))
        events_rat.append(_safe_encode(history_df["rating"], RATING_MAP))
        events_sec.append(_safe_encode(history_df["sector"], SECTOR_MAP))
        events_mat.append(history_df["years_to_maturity"].to_numpy(dtype=np.float64))
        events_dslt.append(history_df["days_since_last_trade"].to_numpy(dtype=np.float64))
        events_spread.append(history_df["observed_spread"].to_numpy(dtype=np.float64))
        events_orig_idx.append(np.full(len(history_df), -1, dtype=np.int64))

    events_day.append(t_days)
    events_rat.append(t_rat)
    events_sec.append(t_sec)
    events_mat.append(t_mat)
    events_dslt.append(t_dslt)
    events_spread.append(t_spread)
    events_orig_idx.append(np.arange(n, dtype=np.int64))

    all_day = np.concatenate(events_day)
    all_rat = np.concatenate(events_rat)
    all_sec = np.concatenate(events_sec)
    all_mat = np.concatenate(events_mat)
    all_dslt = np.concatenate(events_dslt)
    all_spread = np.concatenate(events_spread)
    all_orig_idx = np.concatenate(events_orig_idx)

    order = np.argsort(all_day, kind="mergesort")
    all_day = all_day[order]
    all_rat = all_rat[order]
    all_sec = all_sec[order]
    all_mat = all_mat[order]
    all_dslt = all_dslt[order]
    all_spread = all_spread[order]
    all_orig_idx = all_orig_idx[order]

    # Rolling deque of (day, rating, sector, maturity, spread) for liquid past trades.
    buffer: deque[tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = deque()

    unique_days, day_starts, day_counts = np.unique(
        all_day, return_index=True, return_counts=True
    )

    for day, start, cnt in zip(unique_days, day_starts, day_counts):
        end = start + cnt
        min_day = int(day) - window_days
        while buffer and buffer[0][0] < min_day:
            buffer.popleft()

        orig_slice = all_orig_idx[start:end]
        target_mask = orig_slice >= 0

        if np.any(target_mask) and buffer:
            c_rat = np.concatenate([b[1] for b in buffer])
            c_sec = np.concatenate([b[2] for b in buffer])
            c_mat = np.concatenate([b[3] for b in buffer])
            c_sp = np.concatenate([b[4] for b in buffer])

            q_idx = orig_slice[target_mask]
            q_rat = all_rat[start:end][target_mask]
            q_sec = all_sec[start:end][target_mask]
            q_mat = all_mat[start:end][target_mask]

            # Weighted L1 distance across rating, sector match, and maturity.
            dist = (
                2.0 * np.abs(q_rat[:, None] - c_rat[None, :])
                + 1.5 * (q_sec[:, None] != c_sec[None, :]).astype(np.float64)
                + 0.35 * np.abs(q_mat[:, None] - c_mat[None, :])
            )

            k_eff = min(k_comparables, c_sp.shape[0])
            if k_eff == c_sp.shape[0]:
                top_idx = np.broadcast_to(np.arange(k_eff), (len(q_idx), k_eff))
            else:
                top_idx = np.argpartition(dist, kth=k_eff - 1, axis=1)[:, :k_eff]

            comp_vals = c_sp[top_idx]
            comp_mean[q_idx] = np.mean(comp_vals, axis=1)
            comp_std[q_idx] = np.std(comp_vals, axis=1)
            comp_count[q_idx] = float(k_eff)

        # Insert today's liquid, finite-spread observations AFTER scoring today's queries.
        liq_mask = (
            (all_dslt[start:end] <= max_comp_days_since_trade)
            & np.isfinite(all_spread[start:end])
        )
        if np.any(liq_mask):
            buffer.append(
                (
                    int(day),
                    all_rat[start:end][liq_mask],
                    all_sec[start:end][liq_mask],
                    all_mat[start:end][liq_mask],
                    all_spread[start:end][liq_mask],
                )
            )

    return comp_mean, comp_std, comp_count


def build_features(
    df: pd.DataFrame,
    context: FeatureContext | None = None,
    history_df: pd.DataFrame | None = None,
    k_comparables: int = 5,
) -> pd.DataFrame:
    """Build leak-free feature matrix X aligned with df.index."""
    required = {
        "day_idx",
        "coupon_rate",
        "years_to_maturity",
        "freq",
        "rating",
        "sector",
        "seniority",
        "issue_size_m",
        "callable",
        "days_since_last_trade",
        "trades_30d",
        "curve_level_3m",
        "curve_level_10y",
        "curve_slope",
        "sector_spread_idx",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for feature building: {sorted(missing)}")

    default_spread = (
        context.default_spread
        if context is not None
        else (float(df["observed_spread"].median()) if "observed_spread" in df.columns and len(df) > 0 else 0.015)
    )

    comp_mean, comp_std, comp_count = _compute_causal_comparables(
        target_df=df,
        history_df=history_df,
        default_spread=default_spread,
        k_comparables=k_comparables,
    )

    issue_size = np.maximum(df["issue_size_m"].to_numpy(dtype=np.float64), 1.0)
    dslt = np.maximum(df["days_since_last_trade"].to_numpy(dtype=np.float64), 0.0)

    X = pd.DataFrame(
        {
            "coupon_rate": df["coupon_rate"].to_numpy(dtype=np.float64),
            "years_to_maturity": df["years_to_maturity"].to_numpy(dtype=np.float64),
            "freq": df["freq"].to_numpy(dtype=np.float64),
            "rating_ord": _safe_encode(df["rating"], RATING_MAP),
            "sector_code": _safe_encode(df["sector"], SECTOR_MAP),
            "seniority_code": _safe_encode(df["seniority"], SENIORITY_MAP),
            "log_issue_size": np.log(issue_size),
            "callable": df["callable"].to_numpy(dtype=np.float64),
            "days_since_last_trade": dslt,
            "log_days_since_last_trade": np.log1p(dslt),
            "trades_30d": df["trades_30d"].to_numpy(dtype=np.float64),
            "curve_level_3m": df["curve_level_3m"].to_numpy(dtype=np.float64),
            "curve_level_10y": df["curve_level_10y"].to_numpy(dtype=np.float64),
            "curve_slope": df["curve_slope"].to_numpy(dtype=np.float64),
            "sector_spread_idx": df["sector_spread_idx"].to_numpy(dtype=np.float64),
            "comp_spread_mean": comp_mean,
            "comp_spread_std": comp_std,
            "comp_count": comp_count,
        },
        index=df.index,
    )

    if not np.all(np.isfinite(X.to_numpy(dtype=np.float64))):
        raise ValueError("Feature matrix contains NaN or Inf after engineering.")

    return X[FEATURE_COLUMNS]
