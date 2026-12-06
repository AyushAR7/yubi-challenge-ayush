# Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Ayush Pandey  
**Institution & Roll Identifier:** VIT Bhopal University | 23BCE10987  
**GitHub Repository Link:** https://github.com/AyushAR7/yubi-challenge-ayush  
**Target Commit Hash:** 4cd4d29ee33ab13020d0ccd9910b32b67d520212

## 1. Problem Definition
Illiquid fixed-income instruments trade infrequently, creating stale quotes and heteroscedastic pricing noise that increases as trading activity drops. Point estimates alone mislead risk desks unless accompanied by mathematically calibrated uncertainty intervals capturing interest-rate structure, market-level spread moves, and liquidity risk.

## 2. Solution Approach with Use Case
Via one command (`make run`), the pipeline runs five deterministic stages:
1. Ingest bond terms (`coupon`, `maturity`, `freq`, `rating`, `sector`, `seniority`, `issue_size`, `callable`), liquidity signals (`days_since_last_trade`, `trades_30d`), and daily Nelson-Siegel curve parameters.
2. Compute leak-free causal k-NN comparable spreads strictly from prior days (`t_comp < t_query`).
3. Train quantile XGBoost on the **residual spread** over `comp_spread_mean` (`0.025..0.975`), eliminating tree range truncation during spread shifts.
4. Calibrate 80/90/95% spread intervals via liquidity-bucketed Mondrian CQR (plus Adaptive Conformal Inference for regime shifts).
5. Map spread intervals monotonically via cash-flow discounting into `[p_lo, p_point, p_hi]`.

**Trade-off:** Anchoring spread residuals over a causal curve + comparable index prevents rate and macro spread shocks from breaking tree models, assuming comparable trades exist within 30 days.

## 3. User Interface Design
CLI-only (`yubi_val.cli run --seed 42 --n 50000`), emitting a summary table, `reports/metrics.json`, and three diagnostic plots (`calibration_curve.png`, `coverage_by_liquidity.png`, `width_vs_liquidity.png`).

## 4. System Architecture & Technical Approach
- **Curve & Pricing (`curve.py`, `pricing.py`):** Continuous Nelson-Siegel zero curve $z(t)$ with $t \to 0$ Taylor stabilization; clean price subtracts documented uniform-period accrued interest from $P_{\text{dirty}}(s) = \sum_i CF_i \exp(-(z(t_i)+s)t_i)$. Vectorized 2D NumPy pricing achieves `46k+ bonds/s` (`< 1e-11` Brent parity); single-bond inference uses `booster.inplace_predict` (`0.78 ms` p50).
- **Spread Inference & Mondrian CQR (`model.py`, `conformal.py`):** XGBoost (`reg:quantileerror`, `tree_method="hist"`) fits mixed tabular features with chronological early stopping and row-wise sorting. On residuals $E_i = \max(\hat{q}_{\text{lo}} - y_i, y_i - \hat{q}_{\text{hi}})$, Mondrian CQR computes $\lceil(n_b+1)(1-\alpha)\rceil/n_b$ quantiles per `days_since_last_trade` quartile (global fallback when $n_b < 100$). Monotonic inversion maps $[s_{\text{lo}}, s_{\text{hi}}]$ to $[P(s_{\text{hi}}), P(s_{\text{lo}})]$.

## 5. Invariants, Concurrency & Edge Conditions
Verified via 15 automated tests in `tests/`:
- Ordering $p_{\text{lo}} \le p_{\text{point}} \le p_{\text{hi}}$ and zero quantile crossing.
- Strict monotonicity $\partial P/\partial s < 0$, $P(T=0) = \text{face}$, round-trip `< 1e-8`.
- Zero future leakage (`day > t` perturbations leave `day <= t` features bitwise identical); zero train/unseen-ISIN overlap.
- Stateless thread-safe inference and bitwise seed determinism (`PYTHONHASHSEED=0`).
- Edge cases: negative/zero maturity, NaNs/Infs, unseen categories, zero-coupon, negative rates, distressed spreads, tiny-bucket fallback.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Python 3.11.15, Windows 10 (20-core CPU), `seed=42`. **Data:** Honest synthetic market (`train=30,000`, `cal=10,000`, `test=10,000`, `stress=5,000`, `heavy_tail=5,000`, `unseen_issues=5,000`); results demonstrate method behavior, not live market returns.

**Standard Test (90% target):**
- Last-Trade: MAE `$1.189`, RMSE `$2.000` | Matrix Pricing: MAE `$1.834`, RMSE `$2.494`
- Plain Price XGB: MAE `$1.194`, RMSE `$1.705`, Cov `83.21%`, Width `$5.740`, Winkler `7.868`
- Uncalibrated Spread XGB: MAE `$0.923`, RMSE `$1.359`, Cov `87.23%`, Width `$3.860`, Winkler `5.324`
- Global Split CQR: MAE `$0.923`, Cov `91.18%`, Width `$4.268`, Winkler `5.280`
- **Mondrian CQR (Ours):** MAE `$0.923`, Cov **`91.11%`**, Width `$4.256`, Winkler `5.283`; 80%/95% calibration: `81.29%` / `94.31%`. Liquidity buckets: Q1 `90.99%` (`$3.590`, `68.0 bps`), Q2 `92.65%` (`$3.936`, `75.9 bps`), Q3 `90.01%` (`$4.178`, `79.2 bps`), Q4 `90.92%` (`$5.483`, `105.9 bps`).

**Generalization (Unseen ISINs, Stress & Heavy-Tail):**
- **Unseen ISINs (250 new bonds):** Plain Price XGB MAE `$1.490` (`75.76%` cov); **Mondrian CQR MAE `$0.830`, Cov `91.10%`** (`81.28%`/`94.10%` at 80/95%).
- **Rate/Spread Stress (`+150 bps` rate, `+80/+200 bps` spread):** Plain Price XGB collapses (`MAE $9.594`, `Cov 6.62%`); Residual-anchored Spread XGB limits MAE to **`$2.405`**, and causal rolling Mondrian + ACI restores **`90.58%`** coverage (vs `57.70%` static).
- **Student-$t(3)$:** Mondrian CQR `91.40%` vs `87.58%` uncalibrated.

**Runtime:** `make run` `27.29s`; single-bond `p50=0.78ms`, `p95=1.01ms`, `p99=1.15ms`; batch `46,257 bonds/s`.

## 7. Trade-Off Analysis & Scalability Limits
Using causal $k$-NN residual anchoring, deterministic `n_jobs=1` histogram trees, and `inplace_predict` yields sub-1ms inference (`feature_build=3.85s`, `train=14.43s`). At 10x scale (500k rows), the daily $k$-NN linear scan bottlenecks; remediation uses partitioned HNSW/FAISS indices, multi-quantile XGBoost, and a streaming ring buffer for ACI recalibration (assuming delayed print arrival in sparse markets).

## 8. AI Assistance Audit Log
- **Tools used:** Antigravity (Google DeepMind coding assistant, Gemini 4 Hydrogen).
- **Bug diagnosed & fixed:** In `test_split_cqr_rolling_window_respects_limit`, the AI-generated test initially split 1,000 calibration points 50/50 (pre/post-shift) and asserted `rolling.global_q_hat > fixed.global_q_hat` at $\alpha = 0.10$. Because 50% shifted points already exceed the 90th percentile, both saturated at `0.020`. Diagnosis: rolling diverges only when contamination is `< alpha` globally and `> alpha` locally; fixed via a `920/80` split (`8%` vs `40%` in a 200-point window).
