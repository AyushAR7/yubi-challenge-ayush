"""Conformalized Quantile Regression (Global Split CQR, Mondrian CQR, Rolling CQR).

Maps calibrated spread-space prediction intervals deterministically to price space
via exact monotonic discounting.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from yubi_val.pricing import batch_price_from_spread


def finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute exact finite-sample conformal quantile: ceil((n + 1)*(1 - alpha)) / n."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"Miscoverage alpha must be in (0, 1), got {alpha}.")
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set cannot be empty.")
    sorted_scores = np.sort(np.asarray(scores, dtype=np.float64))
    rank = int(np.ceil((n + 1) * (1.0 - alpha)))
    idx = min(max(rank - 1, 0), n - 1)
    return float(sorted_scores[idx])


def cqr_nonconformity_scores(
    q_lo: np.ndarray, q_hi: np.ndarray, y_true: np.ndarray
) -> np.ndarray:
    """Signed CQR score E_i = max(q_lo - y_i, y_i - q_hi)."""
    return np.maximum(q_lo - y_true, y_true - q_hi)


class SplitCQR:
    """Global Split Conformalized Quantile Regression calibrator in spread space."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = alpha
        self.q_hat: float = 0.0

    def fit(
        self, q_lo: np.ndarray, q_hi: np.ndarray, y_cal: np.ndarray
    ) -> "SplitCQR":
        scores = cqr_nonconformity_scores(q_lo, q_hi, y_cal)
        self.q_hat = finite_sample_quantile(scores, self.alpha)
        return self

    def predict_spread_interval(
        self, q_lo: np.ndarray, q_med: np.ndarray, q_hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s_lo = np.minimum(q_lo - self.q_hat, q_med)
        s_hi = np.maximum(q_hi + self.q_hat, q_med)
        return s_lo, q_med, s_hi


@dataclass
class MondrianCQR:
    """Liquidity-bucketed Mondrian CQR calibrator with small-bucket global fallback."""

    alpha: float = 0.10
    n_buckets: int = 4
    min_bucket_size: int = 100
    rolling_window: int | None = None
    bucket_edges: np.ndarray = field(default_factory=lambda: np.empty(0))
    global_q_hat: float = 0.0
    bucket_q_hats: dict[int, float] = field(default_factory=dict)
    bucket_counts: dict[int, int] = field(default_factory=dict)
    fallback_used: dict[int, bool] = field(default_factory=dict)

    def assign_buckets(self, days_since_last_trade: np.ndarray) -> np.ndarray:
        """Assign each observation to bucket 0..(n_buckets-1) using frozen quantile edges."""
        if len(self.bucket_edges) == 0:
            raise RuntimeError("MondrianCQR must be fit before assigning buckets.")
        # interior edges only so values outside range map to 0 or n_buckets - 1
        interior = self.bucket_edges[1:-1]
        return np.digitize(days_since_last_trade, interior, right=True)

    def fit(
        self,
        q_lo: np.ndarray,
        q_hi: np.ndarray,
        y_cal: np.ndarray,
        days_since_last_trade: np.ndarray,
    ) -> "MondrianCQR":
        n_total = len(y_cal)
        if n_total == 0:
            raise ValueError("Calibration set cannot be empty.")

        if self.rolling_window is not None and n_total > self.rolling_window:
            sl = slice(n_total - self.rolling_window, n_total)
            q_lo = q_lo[sl]
            q_hi = q_hi[sl]
            y_cal = y_cal[sl]
            days_since_last_trade = days_since_last_trade[sl]

        dslt = np.asarray(days_since_last_trade, dtype=np.float64)
        probs = np.linspace(0.0, 1.0, self.n_buckets + 1)
        edges = np.quantile(dslt, probs)
        # Ensure strictly increasing interior edges if ties occur
        for i in range(1, len(edges)):
            if edges[i] <= edges[i - 1]:
                edges[i] = edges[i - 1] + 1e-6
        self.bucket_edges = edges

        scores = cqr_nonconformity_scores(q_lo, q_hi, y_cal)
        self.global_q_hat = finite_sample_quantile(scores, self.alpha)

        buckets = self.assign_buckets(dslt)
        self.bucket_q_hats = {}
        self.bucket_counts = {}
        self.fallback_used = {}

        for b in range(self.n_buckets):
            mask = buckets == b
            cnt = int(np.sum(mask))
            self.bucket_counts[b] = cnt
            if cnt >= self.min_bucket_size:
                self.bucket_q_hats[b] = finite_sample_quantile(scores[mask], self.alpha)
                self.fallback_used[b] = False
            else:
                self.bucket_q_hats[b] = self.global_q_hat
                self.fallback_used[b] = True

        return self

    def predict_spread_interval(
        self,
        q_lo: np.ndarray,
        q_med: np.ndarray,
        q_hi: np.ndarray,
        days_since_last_trade: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        buckets = self.assign_buckets(np.asarray(days_since_last_trade, dtype=np.float64))
        q_vec = np.array([self.bucket_q_hats[int(b)] for b in buckets], dtype=np.float64)
        s_lo = np.minimum(q_lo - q_vec, q_med)
        s_hi = np.maximum(q_hi + q_vec, q_med)
        return s_lo, q_med, s_hi


def map_spread_interval_to_price(
    df: pd.DataFrame,
    s_lo: np.ndarray,
    s_med: np.ndarray,
    s_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert spread interval [s_lo, s_hi] to price [p_lo, p_hi] via monotonicity."""
    T = df["years_to_maturity"].to_numpy(dtype=np.float64)
    c = df["coupon_rate"].to_numpy(dtype=np.float64)
    f = df["freq"].to_numpy(dtype=np.int64)
    b0 = df["beta0"].to_numpy(dtype=np.float64)
    b1 = df["beta1"].to_numpy(dtype=np.float64)
    b2 = df["beta2"].to_numpy(dtype=np.float64)
    tau = df["tau"].to_numpy(dtype=np.float64)

    # Higher spread yields lower price -> s_hi maps to p_lo, s_lo maps to p_hi.
    p_lo = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s_hi)
    p_pt = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s_med)
    p_hi = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s_lo)

    # Guard against 1e-15 floating-point roundoff when T == 0.
    p_lo = np.minimum(p_lo, p_pt)
    p_hi = np.maximum(p_hi, p_pt)
    return p_lo, p_pt, p_hi
