"""Command-line entry point for the Yubi Problem 2 valuation & calibration pipeline."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from yubi_val.evaluate import run_full_evaluation
from yubi_val.synth_data import generate_synthetic_market


def _print_summary(metrics: dict, total_cli_s: float) -> None:
    test_ab = metrics["test"]["ablations_90"]
    test_base = metrics["test"]["baselines"]
    stress_ab = metrics["stress"]["ablations_90"]
    stress_base = metrics["stress"]["baselines"]
    heavy_ab = metrics["heavy_tail"]["ablations_90"]
    perf = metrics["performance"]

    print("\n=== Yubi Problem 2: Illiquid Asset Valuation & Mondrian CQR ===")
    print(
        f"Rows: train={metrics['environment']['row_counts']['train']}, "
        f"cal={metrics['environment']['row_counts']['calibration']}, "
        f"test={metrics['environment']['row_counts']['test']}, "
        f"stress={metrics['environment']['row_counts']['stress']}"
    )
    print(f"Total end-to-end runtime: {total_cli_s:.2f}s | Seed: {metrics['environment']['seed']}")
    print("\n--- Standard Test Set (90% Nominal Coverage) ---")
    print(f"{'Method':<30} {'MAE($)':>8} {'RMSE($)':>8} {'Cov(%)':>8} {'Width($)':>9} {'Winkler':>9}")
    print("-" * 76)
    print(f"{'Last-Trade Baseline':<30} {test_base['last_trade']['mae_price']:>8.3f} {test_base['last_trade']['rmse_price']:>8.3f} {'-':>8} {'-':>9} {'-':>9}")
    print(f"{'Matrix Pricing (RatingxMat)':<30} {test_base['matrix_pricing']['mae_price']:>8.3f} {test_base['matrix_pricing']['rmse_price']:>8.3f} {'-':>8} {'-':>9} {'-':>9}")
    px = test_base["plain_price_xgb_90"]
    print(f"{'Plain Price XGBoost':<30} {px['mae_price']:>8.3f} {px['rmse_price']:>8.3f} {px['coverage']*100:>7.2f}% {px['mean_width_price']:>9.3f} {px['winkler_score']:>9.3f}")
    for key, label in [
        ("uncalibrated_spread_xgb", "Spread XGB (Uncalibrated)"),
        ("global_cqr", "Spread XGB + Global CQR"),
        ("mondrian_cqr", "Spread XGB + Mondrian CQR"),
    ]:
        m = test_ab[key]
        print(f"{label:<30} {m['mae_price']:>8.3f} {m['rmse_price']:>8.3f} {m['coverage']*100:>7.2f}% {m['mean_width_price']:>9.3f} {m['winkler_score']:>9.3f}")

    print("\n--- Liquidity Bucket 90% Coverage (Test Set) ---")
    for bname, vals in metrics["test"]["stratified_mondrian_90"]["by_liquidity_bucket"].items():
        gcov = metrics["test"]["stratified_global_90"]["by_liquidity_bucket"][bname]["coverage"]
        print(
            f"{bname:<20} | Global Cov: {gcov*100:5.2f}% | Mondrian Cov: {vals['coverage']*100:5.2f}% | "
            f"Width: ${vals['mean_width_price']:.3f} ({vals['mean_width_bps']:.1f} bps)"
        )

    print("\n--- Rate-Shock + Spread-Widening Stress Set ---")
    print(
        f"Plain Price XGB MAE: ${stress_base['plain_price_xgb_90']['mae_price']:.3f} (Cov: {stress_base['plain_price_xgb_90']['coverage']*100:.2f}%) | "
        f"Fixed Mondrian MAE: ${stress_ab['mondrian_cqr']['mae_price']:.3f} (Cov: {stress_ab['mondrian_cqr']['coverage']*100:.2f}%) | "
        f"Online Rolling Mondrian Cov: {metrics['stress']['online_rolling_mondrian_90']['coverage']*100:.2f}%"
    )
    print(
        f"Heavy-Tail (Student-t) Mondrian Cov: {heavy_ab['mondrian_cqr']['coverage']*100:.2f}% "
        f"(Uncal: {heavy_ab['uncalibrated_spread_xgb']['coverage']*100:.2f}%)"
    )
    unseen_ab = metrics["unseen_issues"]["ablations_90"]
    unseen_base = metrics["unseen_issues"]["baselines"]
    print(
        f"Unseen-ISIN Holdout: Last-Trade MAE ${unseen_base['last_trade']['mae_price']:.3f} | "
        f"Mondrian CQR MAE ${unseen_ab['mondrian_cqr']['mae_price']:.3f} "
        f"(Cov: {unseen_ab['mondrian_cqr']['coverage']*100:.2f}%)"
    )
    print(
        f"\nLatency (single bond): p50={perf['single_bond_latency_ms']['p50']}ms, "
        f"p95={perf['single_bond_latency_ms']['p95']}ms, "
        f"p99={perf['single_bond_latency_ms']['p99']}ms | "
        f"Batch throughput: {perf['batch_throughput_bonds_per_sec']:.0f} bonds/s"
    )
    print("Reports written to: reports/metrics.json and reports/*.png\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Yubi Problem 2 Valuation CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run full synthetic generation, training, calibration, and reporting.")
    run_p.add_argument("--seed", type=int, default=42)
    run_p.add_argument("--n", type=int, default=50000)
    run_p.add_argument("--data-dir", type=str, default="data")
    run_p.add_argument("--reports-dir", type=str, default="reports")

    args = parser.parse_args(argv)
    if args.command == "run":
        t0 = time.perf_counter()
        datasets = generate_synthetic_market(seed=args.seed, n_rows=args.n)

        data_dir = Path(args.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        datasets.train.to_parquet(data_dir / "train.parquet", index=False)
        datasets.calibration.to_parquet(data_dir / "calibration.parquet", index=False)
        datasets.test.to_parquet(data_dir / "test.parquet", index=False)
        datasets.stress.to_parquet(data_dir / "stress.parquet", index=False)
        datasets.heavy_tail.to_parquet(data_dir / "heavy_tail.parquet", index=False)

        metrics = run_full_evaluation(datasets, seed=args.seed, reports_dir=args.reports_dir)
        total_cli_s = time.perf_counter() - t0
        metrics["performance"]["total_make_run_s"] = round(total_cli_s, 3)

        with open(Path(args.reports_dir) / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        _print_summary(metrics, total_cli_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
