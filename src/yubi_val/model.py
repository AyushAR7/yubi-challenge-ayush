"""Quantile XGBoost spread inference model and baseline pricing models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

from yubi_val.pricing import batch_price_from_spread


DEFAULT_QUANTILES = (0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975)


def _split_train_early_stop(
    X: pd.DataFrame, y: np.ndarray, val_frac: float = 0.15
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    """Chronological tail split of training data for early stopping (no future leakage)."""
    n = len(X)
    cut = max(1, int((1.0 - val_frac) * n))
    return X.iloc[:cut], y[:cut], X.iloc[cut:], y[cut:]


class SpreadQuantileModel:
    """XGBoost quantile regressors predicting residual spread over causal comparables."""

    def __init__(
        self,
        quantiles: tuple[float, ...] = DEFAULT_QUANTILES,
        seed: int = 42,
        n_estimators: int = 240,
        max_depth: int = 5,
        learning_rate: float = 0.06,
        anchor_col: str | None = "comp_spread_mean",
    ) -> None:
        self.quantiles = tuple(sorted(quantiles))
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.anchor_col = anchor_col
        self.models: dict[float, xgb.XGBRegressor] = {}

    def _anchor(self, X: pd.DataFrame) -> np.ndarray:
        if self.anchor_col is not None and self.anchor_col in X.columns:
            return X[self.anchor_col].to_numpy(dtype=np.float64)
        return np.zeros(len(X), dtype=np.float64)

    def fit(self, X_train: pd.DataFrame, y_spread: np.ndarray) -> "SpreadQuantileModel":
        y_target = np.asarray(y_spread, dtype=np.float64) - self._anchor(X_train)
        X_tr, y_tr, X_val, y_val = _split_train_early_stop(X_train, y_target)
        self.models = {}
        for q in self.quantiles:
            reg = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=float(q),
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=10,
                reg_lambda=1.5,
                tree_method="hist",
                early_stopping_rounds=25,
                random_state=self.seed,
                n_jobs=-1,
            )
            reg.fit(
                X_tr,
                y_tr,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            self.models[q] = reg
        return self

    def predict_all_quantiles(self, X: pd.DataFrame) -> np.ndarray:
        """Predict all trained quantiles and sort per row to eliminate quantile crossing."""
        if not self.models:
            raise RuntimeError("SpreadQuantileModel must be fit before calling predict.")
        anchor = self._anchor(X)[:, None]
        preds = np.column_stack([self.models[q].predict(X) for q in self.quantiles]) + anchor
        return np.sort(preds, axis=1)

    def predict_interval_components(
        self, X: pd.DataFrame, alpha: float = 0.10
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (q_lo, q_med, q_hi) for miscoverage rate alpha."""
        all_q = self.predict_all_quantiles(X)
        q_arr = np.array(self.quantiles, dtype=np.float64)

        target_lo = alpha / 2.0
        target_med = 0.50
        target_hi = 1.0 - alpha / 2.0

        idx_lo = int(np.argmin(np.abs(q_arr - target_lo)))
        idx_med = int(np.argmin(np.abs(q_arr - target_med)))
        idx_hi = int(np.argmin(np.abs(q_arr - target_hi)))

        return all_q[:, idx_lo], all_q[:, idx_med], all_q[:, idx_hi]

    def predict_single_interval_components(
        self, x_row_f32: np.ndarray, anchor_val: float = 0.0, alpha: float = 0.10
    ) -> tuple[float, float, float]:
        """Low-latency single-row inference via DMatrix-free booster.inplace_predict."""
        if not self.models:
            raise RuntimeError("SpreadQuantileModel must be fit before calling predict.")
        q_arr = np.array(self.quantiles, dtype=np.float64)
        q_lo = float(self.quantiles[int(np.argmin(np.abs(q_arr - alpha / 2.0)))])
        q_med = float(self.quantiles[int(np.argmin(np.abs(q_arr - 0.50)))])
        q_hi = float(self.quantiles[int(np.argmin(np.abs(q_arr - (1.0 - alpha / 2.0))))])

        vals = sorted(
            float(self.models[q].get_booster().inplace_predict(x_row_f32)[0]) + anchor_val
            for q in (q_lo, q_med, q_hi)
        )
        return vals[0], vals[1], vals[2]


class LastTradeBaseline:
    """Naive baseline: predicts each bond's most recent observed clean price."""

    def __init__(self) -> None:
        self.fallback_price: float = 100.0

    def fit(self, train_df: pd.DataFrame) -> "LastTradeBaseline":
        self.fallback_price = float(train_df["observed_price"].median())
        return self

    def predict_price(self, df: pd.DataFrame) -> np.ndarray:
        ltp = df["last_trade_price"].to_numpy(dtype=np.float64)
        return np.where(np.isfinite(ltp), ltp, self.fallback_price)


@dataclass
class MatrixPricingBaseline:
    """Matrix pricing baseline: mean training spread per (rating x maturity bucket)."""

    maturity_bins: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 100.0)

    def __post_init__(self) -> None:
        self.cell_spreads: dict[tuple[str, int], float] = {}
        self.rating_spreads: dict[str, float] = {}
        self.global_spread: float = 0.015

    def _mat_bucket(self, maturities: np.ndarray) -> np.ndarray:
        bins = np.asarray(self.maturity_bins, dtype=np.float64)
        return np.clip(np.digitize(maturities, bins[1:-1], right=False), 0, len(bins) - 2)

    def fit(self, train_df: pd.DataFrame) -> "MatrixPricingBaseline":
        df_tmp = pd.DataFrame(
            {
                "rating": train_df["rating"].astype(str),
                "mat_bucket": self._mat_bucket(
                    train_df["years_to_maturity"].to_numpy(dtype=np.float64)
                ),
                "spread": train_df["observed_spread"].to_numpy(dtype=np.float64),
            }
        )
        self.global_spread = float(df_tmp["spread"].mean())
        self.rating_spreads = df_tmp.groupby("rating")["spread"].mean().to_dict()
        self.cell_spreads = (
            df_tmp.groupby(["rating", "mat_bucket"])["spread"].mean().to_dict()
        )
        return self

    def predict_spread(self, df: pd.DataFrame) -> np.ndarray:
        ratings = df["rating"].astype(str).to_numpy()
        mbuckets = self._mat_bucket(df["years_to_maturity"].to_numpy(dtype=np.float64))
        out = np.empty(len(df), dtype=np.float64)
        for i in range(len(df)):
            r = ratings[i]
            mb = int(mbuckets[i])
            if (r, mb) in self.cell_spreads:
                out[i] = self.cell_spreads[(r, mb)]
            elif r in self.rating_spreads:
                out[i] = self.rating_spreads[r]
            else:
                out[i] = self.global_spread
        return out

    def predict_price(self, df: pd.DataFrame) -> np.ndarray:
        spreads = self.predict_spread(df)
        return batch_price_from_spread(
            years_to_maturity=df["years_to_maturity"].to_numpy(dtype=np.float64),
            coupon_rate=df["coupon_rate"].to_numpy(dtype=np.float64),
            freq=df["freq"].to_numpy(dtype=np.int64),
            beta0=df["beta0"].to_numpy(dtype=np.float64),
            beta1=df["beta1"].to_numpy(dtype=np.float64),
            beta2=df["beta2"].to_numpy(dtype=np.float64),
            tau=df["tau"].to_numpy(dtype=np.float64),
            spread=spreads,
        )


class PlainPriceXGBBaseline:
    """Direct price-space quantile XGBoost baseline (no structural curve layer)."""

    def __init__(
        self,
        quantiles: tuple[float, ...] = (0.05, 0.50, 0.95),
        seed: int = 42,
        n_estimators: int = 240,
        max_depth: int = 5,
        learning_rate: float = 0.06,
    ) -> None:
        self.quantiles = tuple(sorted(quantiles))
        self.seed = seed
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.models: dict[float, xgb.XGBRegressor] = {}

    def fit(self, X_train: pd.DataFrame, y_price: np.ndarray) -> "PlainPriceXGBBaseline":
        X_tr, y_tr, X_val, y_val = _split_train_early_stop(X_train, y_price)
        self.models = {}
        for q in self.quantiles:
            reg = xgb.XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=float(q),
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                learning_rate=self.learning_rate,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=10,
                reg_lambda=1.5,
                tree_method="hist",
                early_stopping_rounds=25,
                random_state=self.seed,
                n_jobs=-1,
            )
            reg.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
            self.models[q] = reg
        return self

    def predict_price_interval(
        self, X: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        preds = np.column_stack([self.models[q].predict(X) for q in self.quantiles])
        preds = np.sort(preds, axis=1)
        return preds[:, 0], preds[:, 1], preds[:, 2]
