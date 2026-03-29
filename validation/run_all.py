"""
validation/run_all.py — Run all validation experiments in sequence.

Runs:
  1. Regression baseline (vanilla TOPSIS scores saved for reference)
  2. Ablation study (6 variants, Spearman's rho vs vanilla)
  3. Sensitivity analysis (parameter sweep, Spearman's rho vs default SA-TOPSIS)
  4. Moran's I (spatial autocorrelation on raw and smoothed scores)

All outputs written to validation/outputs/.

Usage:
  python -m validation.run_all
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from sa_topsis import load_or_compute_artifacts
from topsis_engine import equal_weights, topsis_rank
from validation.ablation import run_ablation, save_ablation_results
from validation.moran import run_morans_i, save_morans_i_results
from validation.sensitivity import run_sensitivity, save_sensitivity_results

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("validation/outputs")


def save_regression_baseline(master_df: pd.DataFrame) -> None:
    """Save vanilla TOPSIS scores as the regression baseline."""
    logger.info("Computing regression baseline (vanilla TOPSIS) ...")
    weights = equal_weights()
    ranked, excluded = topsis_rank(master_df, weights)

    baseline = ranked[["lsoa_code", "lsoa_name", "la_name", "topsis_score", "topsis_rank"]].copy()
    baseline["excluded"] = False

    if len(excluded) > 0:
        excl = excluded[["lsoa_code", "lsoa_name", "la_name"]].copy()
        excl["topsis_score"] = pd.array([None] * len(excl), dtype="Float64")
        excl["topsis_rank"] = pd.array([None] * len(excl), dtype="Int64")
        excl["excluded"] = True
        baseline = pd.concat([baseline, excl], ignore_index=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "regression_baseline.csv"
    baseline.to_csv(out_path, index=False)
    logger.info(f"Regression baseline saved to {out_path} ({len(ranked)} ranked, {len(excluded)} excluded)")


def run_all() -> None:
    """Run all validation experiments in sequence."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    total_start = time.time()
    logger.info("=" * 60)
    logger.info("Brit-Value SA-TOPSIS Validation Suite")
    logger.info("=" * 60)

    logger.info("Loading master table ...")
    master_df = pd.read_csv("data/master_table.csv")
    logger.info(f"Loaded {len(master_df)} LSOAs")

    logger.info("Loading or computing SA-TOPSIS artifacts ...")
    artifacts = load_or_compute_artifacts(master_df, "data/artifacts/")

    # Step 1: Regression baseline
    logger.info("\n--- Step 1/4: Regression baseline ---")
    t0 = time.time()
    save_regression_baseline(master_df)
    logger.info(f"Done in {time.time() - t0:.1f}s")

    # Step 2: Ablation study
    logger.info("\n--- Step 2/4: Ablation study ---")
    t0 = time.time()
    ablation_results = run_ablation(master_df, artifacts)
    save_ablation_results(ablation_results)
    logger.info(f"Done in {time.time() - t0:.1f}s")
    print("\nAblation results:")
    print(ablation_results[["variant", "overall_rho"]].to_string(index=False))

    # Step 3: Sensitivity analysis
    logger.info("\n--- Step 3/4: Sensitivity analysis ---")
    t0 = time.time()
    sensitivity_results = run_sensitivity(master_df, artifacts)
    save_sensitivity_results(sensitivity_results)
    logger.info(f"Done in {time.time() - t0:.1f}s")
    print("\nSensitivity results:")
    print(sensitivity_results.to_string(index=False))

    # Step 4: Moran's I
    logger.info("\n--- Step 4/4: Moran's I ---")
    t0 = time.time()
    morans_results = run_morans_i(master_df, artifacts)
    save_morans_i_results(morans_results)
    logger.info(f"Done in {time.time() - t0:.1f}s")
    print("\nMoran's I results:")
    print(morans_results.to_string(index=False))

    total_elapsed = time.time() - total_start
    logger.info(f"\nAll validation experiments complete in {total_elapsed:.1f}s")
    logger.info(f"Outputs written to {OUTPUT_DIR.resolve()}/")


if __name__ == "__main__":
    run_all()
