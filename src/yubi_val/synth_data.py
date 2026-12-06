"""Structured, deterministic synthetic fixed-income market data generator.

Generates realistic corporate bond trade observations with:
- Persistent bond universe (ratings, sectors, seniority, issue size, callability)
- Latent liquidity driving trading frequency, days-since-last-trade, and
  heteroscedastic spread volatility (illiquid bonds are materially noisier)
- Time-varying Nelson-Siegel benchmark curves and sector spread regimes
- Strict chronological splits (train / calibration / test) plus out-of-sample
  rate-shock stress and heavy-tailed Student-t misspecified evaluation sets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from yubi_val.curve import NelsonSiegelParams, curve_summary
from yubi_val.pricing import BondSpec, batch_price_from_spread, spread_from_price

RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B")
SECTORS = ("Financials", "Industrials", "Utilities", "Energy", "Tech", "Healthcare")
SENIORITIES = ("Secured", "Senior Unsecured", "Subordinated")

# Baseline credit spread levels (decimal, e.g., 0.0120 = 120 bps)
RATING_BASE_SPREAD = {
    "AAA": 0.0035,
    "AA": 0.0055,
    "A": 0.0085,
    "BBB": 0.0135,
    "BB": 0.0260,
    "B": 0.0440,
}

SECTOR_EFFECT = {
    "Financials": 0.0010,
    "Industrials": 0.0005,
    "Utilities": -0.0008,
    "Energy": 0.0028,
    "Tech": -0.0004,
    "Healthcare": 0.0002,
}

SENIORITY_EFFECT = {
    "Secured": -0.0025,
    "Senior Unsecured": 0.0000,
    "Subordinated": 0.0055,
}


@dataclass(frozen=True)
class SyntheticMarketDatasets:
    """Time-ordered datasets for training, calibration, testing, and stress checks."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    stress: pd.DataFrame
    heavy_tail: pd.DataFrame
    unseen_issues: pd.DataFrame
    full_timeline: pd.DataFrame


def _generate_bond_universe(
    rng: np.random.Generator, n_bonds: int = 1200, bond_id_offset: int = 0
) -> pd.DataFrame:
    rating_probs = np.array([0.08, 0.14, 0.26, 0.28, 0.15, 0.09])
    rating_idx = rng.choice(len(RATINGS), size=n_bonds, p=rating_probs)
    ratings = np.array(RATINGS)[rating_idx]

    sector_idx = rng.integers(0, len(SECTORS), size=n_bonds)
    sectors = np.array(SECTORS)[sector_idx]

    sen_probs = np.array([0.20, 0.65, 0.15])
    seniorities = np.array(SENIORITIES)[rng.choice(len(SENIORITIES), size=n_bonds, p=sen_probs)]

    # Issue size ($M) correlated mildly with investment grade status
    ig_bonus = np.where(rating_idx <= 3, 0.45, -0.25)
    log_issue = rng.normal(loc=6.0 + ig_bonus, scale=0.75, size=n_bonds)
    issue_size_m = np.clip(np.exp(log_issue), 40.0, 5000.0)

    # Latent liquidity L in [0.05, 0.98]: higher for large IG bonds, noisy across bonds
    norm_size = (np.log(issue_size_m) - 5.5) / 1.5
    raw_liq = 0.65 * norm_size - 0.35 * (rating_idx - 2.5) + rng.normal(0.0, 0.9, size=n_bonds)
    latent_liquidity = np.clip(1.0 / (1.0 + np.exp(-raw_liq)), 0.04, 0.97)

    callable_prob = np.where(rating_idx >= 4, 0.45, 0.20)
    is_callable = (rng.random(n_bonds) < callable_prob).astype(np.int64)

    freq = rng.choice([0, 1, 2], size=n_bonds, p=[0.06, 0.12, 0.82])
    initial_maturity = rng.uniform(2.0, 16.0, size=n_bonds)

    # Coupon roughly anchored near issuance yield
    base_sp = np.array([RATING_BASE_SPREAD[r] for r in ratings])
    coupon_rate = np.where(
        freq == 0,
        0.0,
        np.clip(0.048 + base_sp + rng.normal(0.0, 0.008, size=n_bonds), 0.015, 0.14),
    )

    # Persistent idiosyncratic spread factor per bond
    idio_spread = rng.normal(0.0, 0.0020, size=n_bonds)

    return pd.DataFrame(
        {
            "bond_id": np.arange(bond_id_offset, bond_id_offset + n_bonds, dtype=np.int64),
            "rating": ratings,
            "rating_ord": rating_idx.astype(np.int64),
            "sector": sectors,
            "sector_code": sector_idx.astype(np.int64),
            "seniority": seniorities,
            "issue_size_m": issue_size_m,
            "log_issue_size": np.log(issue_size_m),
            "callable": is_callable,
            "freq": freq.astype(np.int64),
            "coupon_rate": coupon_rate,
            "initial_maturity": initial_maturity,
            "latent_liquidity": latent_liquidity,
            "idio_spread": idio_spread,
        }
    )


def _invert_prices_fast(
    df_chunk: pd.DataFrame, initial_spreads: np.ndarray
) -> np.ndarray:
    """Recover clean-price-implied spreads using vectorized Newton steps + Brent fallback."""
    T = df_chunk["years_to_maturity"].to_numpy(dtype=np.float64)
    c = df_chunk["coupon_rate"].to_numpy(dtype=np.float64)
    f = df_chunk["freq"].to_numpy(dtype=np.int64)
    b0 = df_chunk["beta0"].to_numpy(dtype=np.float64)
    b1 = df_chunk["beta1"].to_numpy(dtype=np.float64)
    b2 = df_chunk["beta2"].to_numpy(dtype=np.float64)
    tau = df_chunk["tau"].to_numpy(dtype=np.float64)
    p_target = df_chunk["observed_price"].to_numpy(dtype=np.float64)

    s = initial_spreads.copy()
    eps = 1e-5
    for _ in range(5):
        p0 = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s)
        p1 = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s + eps)
        dp_ds = (p1 - p0) / eps
        step = np.where(np.abs(dp_ds) > 1e-8, (p0 - p_target) / dp_ds, 0.0)
        s = np.clip(s - np.clip(step, -0.1, 0.1), -0.5, 2.0)

    p_check = batch_price_from_spread(T, c, f, b0, b1, b2, tau, s)
    bad_idx = np.where(np.abs(p_check - p_target) > 1e-6)[0]
    for i in bad_idx:
        bond = BondSpec(coupon_rate=float(c[i]), years_to_maturity=float(T[i]), freq=int(f[i]))
        curve = NelsonSiegelParams(float(b0[i]), float(b1[i]), float(b2[i]), float(tau[i]))
        try:
            s[i] = spread_from_price(bond, curve, float(p_target[i]))
        except ValueError:
            pass
    return s


def _simulate_regime(
    rng: np.random.Generator,
    universe: pd.DataFrame,
    n_days: int,
    n_rows: int,
    start_day_idx: int,
    beta0_init: float,
    beta1_init: float,
    beta2_init: float,
    macro_init: float,
    sector_state_init: np.ndarray,
    last_trade_day: np.ndarray,
    last_trade_price: np.ndarray,
    trade_history: list[list[int]],
    rate_shock: float = 0.0,
    spread_shock_ig: float = 0.0,
    spread_shock_hy: float = 0.0,
    noise_scale: float = 1.0,
    heavy_tail: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Simulate a contiguous market period while preserving bond trade history."""
    n_bonds = len(universe)
    liq = universe["latent_liquidity"].to_numpy()
    rating_ord = universe["rating_ord"].to_numpy()
    sector_code = universe["sector_code"].to_numpy()
    seniorities = universe["seniority"].to_numpy()
    is_callable = universe["callable"].to_numpy()
    init_mat = universe["initial_maturity"].to_numpy()
    coupon = universe["coupon_rate"].to_numpy()
    freq = universe["freq"].to_numpy()
    idio_spread = universe["idio_spread"].to_numpy()
    ratings = universe["rating"].to_numpy()
    sectors = universe["sector"].to_numpy()
    issue_size_m = universe["issue_size_m"].to_numpy()
    log_issue_size = universe["log_issue_size"].to_numpy()

    base_sp_vec = np.array([RATING_BASE_SPREAD[r] for r in ratings])
    sec_eff_vec = np.array([SECTOR_EFFECT[s] for s in sectors])
    sen_eff_vec = np.array([SENIORITY_EFFECT[s] for s in seniorities])

    # Daily sampling weights driven by latent liquidity
    trade_weights = (0.08 + 1.8 * (liq ** 1.6))
    trade_probs = trade_weights / np.sum(trade_weights)

    base_per_day = n_rows // n_days
    rem = n_rows % n_days
    counts_per_day = np.full(n_days, base_per_day, dtype=np.int64)
    counts_per_day[:rem] += 1

    b0 = beta0_init + rate_shock
    b1 = beta1_init + (0.008 if rate_shock > 0 else 0.0)
    b2 = beta2_init
    tau = 2.0
    macro = macro_init
    sec_state = sector_state_init.copy()

    records: list[dict] = []

    for d_off in range(n_days):
        day = start_day_idx + d_off

        # Evolve curve & market factors (mean-reverting AR(1) + occasional widening)
        b0 = 0.985 * b0 + 0.015 * (0.055 + rate_shock) + rng.normal(0.0, 0.0005)
        b1 = 0.98 * b1 + 0.02 * (-0.014 + (0.008 if rate_shock > 0 else 0.0)) + rng.normal(0.0, 0.0004)
        b2 = 0.98 * b2 + 0.02 * 0.008 + rng.normal(0.0, 0.0004)

        shock_jump = 0.0035 if rng.random() < 0.015 else 0.0
        macro = 0.96 * macro + shock_jump + rng.normal(0.0, 0.0004)
        sec_state = 0.95 * sec_state + rng.normal(0.0, 0.0004, size=len(SECTORS))

        curve = NelsonSiegelParams(beta0=float(b0), beta1=float(b1), beta2=float(b2), tau=tau)
        c_3m, c_10y, c_slope = curve_summary(curve)

        k_today = min(int(counts_per_day[d_off]), n_bonds)
        chosen = rng.choice(n_bonds, size=k_today, replace=False, p=trade_probs)

        # Time decay on maturities (wrapped smoothly to stay in [0.5, 16.0]y)
        elapsed_years = day / 252.0
        T_today = 0.5 + np.mod(init_mat[chosen] - elapsed_years - 0.5, 15.0)

        # Strictly causal liquidity stats before recording today's trade
        dslt = np.where(last_trade_day[chosen] >= 0, day - last_trade_day[chosen], 90)
        dslt = np.clip(dslt, 1, 180)
        ltp = last_trade_price[chosen].copy()

        trades_30d = np.empty(k_today, dtype=np.int64)
        cutoff_30 = day - 30
        for idx_pos, b_id in enumerate(chosen):
            hist = trade_history[b_id]
            trades_30d[idx_pos] = sum(1 for td in hist if td >= cutoff_30 and td < day)

        # True structural spread components
        liq_b = liq[chosen]
        mat_slope = 0.00045 * np.sqrt(T_today)
        call_prem = is_callable[chosen] * (0.0018 + 0.0012 * (rating_ord[chosen] >= 3))
        liq_prem = 0.0085 * ((1.0 - liq_b) ** 1.5)
        regime_addon = np.where(rating_ord[chosen] <= 3, spread_shock_ig, spread_shock_hy)
        sec_idx_val = macro + sec_state[sector_code[chosen]]

        # Heteroscedastic spread noise: illiquid bonds are substantially noisier
        sigma_spread = noise_scale * (0.00045 + 0.0042 * ((1.0 - liq_b) ** 2))
        if heavy_tail:
            # Misspecified variant: Student-t(df=3) + unmodeled callable x illiquidity interaction
            t_draw = rng.standard_t(df=3.0, size=k_today) / np.sqrt(3.0)
            eps_spread = sigma_spread * t_draw + 0.0035 * is_callable[chosen] * (1.0 - liq_b)
        else:
            eps_spread = rng.normal(0.0, sigma_spread)

        true_spread = (
            base_sp_vec[chosen]
            + sec_eff_vec[chosen]
            + sen_eff_vec[chosen]
            + mat_slope
            + call_prem
            + liq_prem
            + sec_idx_val
            + idio_spread[chosen]
            + regime_addon
            + eps_spread
        )
        true_spread = np.maximum(true_spread, -0.01)

        clean_true = batch_price_from_spread(
            years_to_maturity=T_today,
            coupon_rate=coupon[chosen],
            freq=freq[chosen],
            beta0=np.full(k_today, b0),
            beta1=np.full(k_today, b1),
            beta2=np.full(k_today, b2),
            tau=np.full(k_today, tau),
            spread=true_spread,
        )
        # Small microstructure tick noise
        tick_sigma = 0.015 + 0.045 * (1.0 - liq_b)
        obs_price = np.maximum(clean_true + rng.normal(0.0, tick_sigma), 2.0)

        for idx_pos, b_pos in enumerate(chosen):
            b_id = int(universe["bond_id"].iloc[b_pos])
            records.append(
                {
                    "day_idx": int(day),
                    "bond_id": b_id,
                    "rating": str(ratings[b_pos]),
                    "rating_ord": int(rating_ord[b_pos]),
                    "sector": str(sectors[b_pos]),
                    "sector_code": int(sector_code[b_pos]),
                    "seniority": str(seniorities[b_pos]),
                    "issue_size_m": float(issue_size_m[b_pos]),
                    "log_issue_size": float(log_issue_size[b_pos]),
                    "callable": int(is_callable[b_pos]),
                    "freq": int(freq[b_pos]),
                    "coupon_rate": float(coupon[b_pos]),
                    "years_to_maturity": float(T_today[idx_pos]),
                    "latent_liquidity": float(liq_b[idx_pos]),
                    "days_since_last_trade": int(dslt[idx_pos]),
                    "trades_30d": int(trades_30d[idx_pos]),
                    "last_trade_price": float(ltp[idx_pos]),
                    "beta0": float(b0),
                    "beta1": float(b1),
                    "beta2": float(b2),
                    "tau": float(tau),
                    "curve_level_3m": c_3m,
                    "curve_level_10y": c_10y,
                    "curve_slope": c_slope,
                    "sector_spread_idx": float(sec_idx_val[idx_pos]),
                    "true_spread": float(true_spread[idx_pos]),
                    "observed_price": float(obs_price[idx_pos]),
                }
            )
            last_trade_day[b_pos] = day
            last_trade_price[b_pos] = float(obs_price[idx_pos])
            trade_history[b_pos].append(day)

    df = pd.DataFrame.from_records(records)
    df["observed_spread"] = _invert_prices_fast(
        df, df["true_spread"].to_numpy(dtype=np.float64)
    )

    state = {
        "beta0": b0,
        "beta1": b1,
        "beta2": b2,
        "macro": macro,
        "sec_state": sec_state,
        "next_day": start_day_idx + n_days,
    }
    return df, state


def generate_synthetic_market(
    seed: int = 42,
    n_rows: int = 50000,
    n_bonds: int = 1200,
    n_days: int = 500,
    n_stress: int = 5000,
) -> SyntheticMarketDatasets:
    """Generate deterministic time-split datasets plus stress & heavy-tail regimes."""
    rng = np.random.default_rng(seed)
    universe = _generate_bond_universe(rng, n_bonds=n_bonds)

    last_trade_day = np.full(n_bonds, -1, dtype=np.int64)
    last_trade_price = np.full(n_bonds, np.nan, dtype=np.float64)
    trade_history: list[list[int]] = [[] for _ in range(n_bonds)]

    # Burn-in period (60 days) so day 0 has realistic trade history
    burnin_rows = max(2000, int(0.12 * n_rows))
    _, state = _simulate_regime(
        rng=rng,
        universe=universe,
        n_days=60,
        n_rows=burnin_rows,
        start_day_idx=0,
        beta0_init=0.055,
        beta1_init=-0.014,
        beta2_init=0.008,
        macro_init=0.0,
        sector_state_init=np.zeros(len(SECTORS)),
        last_trade_day=last_trade_day,
        last_trade_price=last_trade_price,
        trade_history=trade_history,
    )

    # Main 500-day timeline (train 60% / cal 20% / test 20%)
    main_df, state = _simulate_regime(
        rng=rng,
        universe=universe,
        n_days=n_days,
        n_rows=n_rows,
        start_day_idx=state["next_day"],
        beta0_init=state["beta0"],
        beta1_init=state["beta1"],
        beta2_init=state["beta2"],
        macro_init=state["macro"],
        sector_state_init=state["sec_state"],
        last_trade_day=last_trade_day,
        last_trade_price=last_trade_price,
        trade_history=trade_history,
    )

    unique_days = np.sort(main_df["day_idx"].unique())
    t_end = unique_days[int(0.60 * len(unique_days)) - 1]
    c_end = unique_days[int(0.80 * len(unique_days)) - 1]

    train_df = main_df[main_df["day_idx"] <= t_end].reset_index(drop=True)
    cal_df = main_df[(main_df["day_idx"] > t_end) & (main_df["day_idx"] <= c_end)].reset_index(drop=True)
    test_df = main_df[main_df["day_idx"] > c_end].reset_index(drop=True)

    # Out-of-sample Stress test: +150 bps rate shock, +80/+200 bps credit widening, 1.5x vol
    stress_days = max(30, n_days // 10)
    stress_df, _ = _simulate_regime(
        rng=rng,
        universe=universe,
        n_days=stress_days,
        n_rows=n_stress,
        start_day_idx=state["next_day"],
        beta0_init=state["beta0"],
        beta1_init=state["beta1"],
        beta2_init=state["beta2"],
        macro_init=state["macro"],
        sector_state_init=state["sec_state"],
        last_trade_day=last_trade_day.copy(),
        last_trade_price=last_trade_price.copy(),
        trade_history=[list(h) for h in trade_history],
        rate_shock=0.015,
        spread_shock_ig=0.008,
        spread_shock_hy=0.020,
        noise_scale=1.5,
        heavy_tail=False,
    )

    # Misspecified Heavy-Tailed variant: Student-t(3) noise + unmodeled interaction
    heavy_df, _ = _simulate_regime(
        rng=rng,
        universe=universe,
        n_days=stress_days,
        n_rows=n_stress,
        start_day_idx=state["next_day"],
        beta0_init=state["beta0"],
        beta1_init=state["beta1"],
        beta2_init=state["beta2"],
        macro_init=state["macro"],
        sector_state_init=state["sec_state"],
        last_trade_day=last_trade_day.copy(),
        last_trade_price=last_trade_price.copy(),
        trade_history=[list(h) for h in trade_history],
        noise_scale=1.1,
        heavy_tail=True,
    )

    # Bond-level holdout: completely unseen newly issued ISINs/bond_ids
    n_unseen_bonds = max(100, n_bonds // 5)
    unseen_universe = _generate_bond_universe(
        rng, n_bonds=n_unseen_bonds, bond_id_offset=n_bonds
    )
    unseen_df, _ = _simulate_regime(
        rng=rng,
        universe=unseen_universe,
        n_days=stress_days,
        n_rows=n_stress,
        start_day_idx=state["next_day"],
        beta0_init=state["beta0"],
        beta1_init=state["beta1"],
        beta2_init=state["beta2"],
        macro_init=state["macro"],
        sector_state_init=state["sec_state"],
        last_trade_day=np.full(n_unseen_bonds, -1, dtype=np.int64),
        last_trade_price=np.full(n_unseen_bonds, np.nan, dtype=np.float64),
        trade_history=[[] for _ in range(n_unseen_bonds)],
    )

    return SyntheticMarketDatasets(
        train=train_df,
        calibration=cal_df,
        test=test_df,
        stress=stress_df,
        heavy_tail=heavy_df,
        unseen_issues=unseen_df,
        full_timeline=main_df,
    )
