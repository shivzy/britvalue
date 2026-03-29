"""
validation/ablation.py — Ablation study for SA-TOPSIS innovations.

Runs 6 variants under equal weights and computes Spearman's rho vs vanilla TOPSIS:
  1. Vanilla TOPSIS (baseline)
  2. Innovation 1 only — criterion-adaptive normalisation
  3. Innovation 2 only — criterion-adaptive ideal/anti-ideal bounds
  4. Innovation 3 only — Mahalanobis distance with regional covariance
  5. Innovation 4 only — spatial smoothing via Queen contiguity
  6. Full SA-TOPSIS (all four innovations)

Outputs: validation/outputs/ablation_results.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from config import ALPHA, CRITERIA_META
from sa_topsis import SATopsissArtifacts, load_or_compute_artifacts
from topsis_engine import equal_weights, topsis_rank

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("validation/outputs")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _equal_weight_vector(criteria_keys: List[str]) -> Dict[str, float]:
    n = len(criteria_keys)
    return {k: 1.0 / n for k in criteria_keys}


def _rank_vanilla(master_df: pd.DataFrame) -> pd.Series:
    """Vanilla TOPSIS — standard vector norm, Euclidean distance, no smoothing."""
    weights = equal_weights()
    ranked, _ = topsis_rank(master_df, weights)
    return ranked.set_index("lsoa_code")["topsis_rank"]


def _rank_custom(
    master_df: pd.DataFrame,
    artifacts: SATopsissArtifacts,
    use_adaptive_norm: bool,
    use_adaptive_bounds: bool,
    use_mahalanobis: bool,
    use_smoothing: bool,
    alpha: float = ALPHA,
) -> pd.Series:
    """
    Generalised ranking function toggling each SA-TOPSIS innovation.
    Always uses equal weights across all criteria.
    """
    criteria_keys = artifacts.criteria_keys
    n_criteria = len(criteria_keys)
    n_lsoas = artifacts.normalized_matrix.shape[0]
    w = np.ones(n_criteria, dtype=np.float64) / n_criteria

    # --- Normalisation ---
    if use_adaptive_norm:
        R = artifacts.normalized_matrix.copy()
    else:
        R = np.full((n_lsoas, n_criteria), np.nan, dtype=np.float64)
        for col_idx, key in enumerate(criteria_keys):
            direction = CRITERIA_META[key]["direction"]
            raw = master_df[key].to_numpy(dtype=np.float64)
            values = -raw if direction == "cost" else raw.copy()
            valid_mask = ~np.isnan(values)
            valid_values = values[valid_mask]
            if len(valid_values) == 0:
                continue
            norm_val = float(np.sqrt(np.sum(valid_values ** 2)))
            if norm_val == 0:
                norm_val = 1.0
            col = np.full(n_lsoas, np.nan, dtype=np.float64)
            col[valid_mask] = valid_values / norm_val
            R[:, col_idx] = col

    # --- Weighted normalised matrix (equal weights, null-safe) ---
    null_mask = np.isnan(R)
    row_weights = np.where(null_mask, 0.0, w)
    row_weight_sums = row_weights.sum(axis=1, keepdims=True)
    row_weight_sums[row_weight_sums == 0.0] = 1.0
    row_weights = row_weights / row_weight_sums
    V = np.where(null_mask, 0.0, R) * row_weights

    # --- PIS / NIS ---
    if use_adaptive_bounds:
        pis_raw = np.array([artifacts.bounds[k]["pis"] for k in criteria_keys])
        nis_raw = np.array([artifacts.bounds[k]["nis"] for k in criteria_keys])
    else:
        pis_raw = np.nanmax(R, axis=0)
        nis_raw = np.nanmin(R, axis=0)

    pis = pis_raw * w
    nis = nis_raw * w
    V = np.clip(V, np.minimum(pis, nis), np.maximum(pis, nis))

    # --- Distances ---
    d_plus = np.zeros(n_lsoas, dtype=np.float64)
    d_minus = np.zeros(n_lsoas, dtype=np.float64)

    if use_mahalanobis:
        for region in np.unique(artifacts.region_labels):
            mask = artifacts.region_labels == region
            inv_S = (
                artifacts.inv_cov[region]
                if region in artifacts.inv_cov and artifacts.inv_cov[region] is not None
                else artifacts.inv_cov_national
            )
            diff_plus = V[mask] - pis
            diff_minus = V[mask] - nis
            d_plus[mask] = np.sqrt(np.maximum(0.0, np.sum((diff_plus @ inv_S) * diff_plus, axis=1)))
            d_minus[mask] = np.sqrt(np.maximum(0.0, np.sum((diff_minus @ inv_S) * diff_minus, axis=1)))
    else:
        d_plus = np.sqrt(np.sum((V - pis) ** 2, axis=1))
        d_minus = np.sqrt(np.sum((V - nis) ** 2, axis=1))

    # --- Closeness coefficient ---
    denom = d_plus + d_minus
    denom[denom == 0.0] = 1e-10
    C = d_minus / denom

    # --- Spatial smoothing ---
    if use_smoothing:
        neighbour_sums = np.array(artifacts.W.sum(axis=1)).ravel()
        C_sa = alpha * C + (1.0 - alpha) * artifacts.W.dot(C)
        C_sa[neighbour_sums == 0.0] = C[neighbour_sums == 0.0]
    else:
        C_sa = C

    lsoa_codes = list(artifacts.lsoa_index.keys())
    return pd.Series(C_sa, index=lsoa_codes).rank(ascending=False, method="min").astype(int)


# ---------------------------------------------------------------------------
# Spearman helpers
# ---------------------------------------------------------------------------

def _spearman_rho(ranks_a: pd.Series, ranks_b: pd.Series) -> float:
    common = ranks_a.index.intersection(ranks_b.index)
    if len(common) < 3:
        return float("nan")
    rho, _ = spearmanr(ranks_a.loc[common].values, ranks_b.loc[common].values)
    return float(rho)


def _spearman_per_region(
    ranks_a: pd.Series,
    ranks_b: pd.Series,
    lsoa_region: Dict[str, str],
) -> Dict[str, float]:
    region_series: Dict[str, List[str]] = {}
    for code, region in lsoa_region.items():
        region_series.setdefault(region, []).append(code)

    result: Dict[str, float] = {}
    for region, codes in region_series.items():
        codes_in_both = [c for c in codes if c in ranks_a.index and c in ranks_b.index]
        if len(codes_in_both) < 3:
            result[region] = float("nan")
            continue
        rho, _ = spearmanr(ranks_a.loc[codes_in_both].values, ranks_b.loc[codes_in_both].values)
        result[region] = float(rho)
    return result


# ---------------------------------------------------------------------------
# Main runner
# ---------------------------------------------------------------------------

def run_ablation(
    master_df: pd.DataFrame,
    artifacts: SATopsissArtifacts,
) -> pd.DataFrame:
    """Run all 6 ablation variants; return DataFrame of Spearman's rho results."""
    logger.info("Running ablation study ...")

    lsoa_region: Dict[str, str] = {
        code: str(artifacts.region_labels[idx])
        for code, idx in artifacts.lsoa_index.items()
    }

    logger.info("  Variant 1/6: Vanilla TOPSIS ...")
    ranks_vanilla = _rank_vanilla(master_df)

    variants = [
        ("Innovation 1 only (adaptive normalisation)",
         lambda: _rank_custom(master_df, artifacts, True, False, False, False)),
        ("Innovation 2 only (adaptive bounds)",
         lambda: _rank_custom(master_df, artifacts, False, True, False, False)),
        ("Innovation 3 only (Mahalanobis distance)",
         lambda: _rank_custom(master_df, artifacts, False, False, True, False)),
        ("Innovation 4 only (spatial smoothing)",
         lambda: _rank_custom(master_df, artifacts, False, False, False, True)),
        ("Full SA-TOPSIS (all innovations)",
         lambda: _rank_custom(master_df, artifacts, True, True, True, True)),
    ]

    rows = []
    vanilla_region_rhos = _spearman_per_region(ranks_vanilla, ranks_vanilla, lsoa_region)
    row: Dict = {"variant": "Vanilla TOPSIS (baseline)", "overall_rho": 1.0}
    for region in vanilla_region_rhos:
        row[f"{region}_rho"] = 1.0
    rows.append(row)

    for i, (name, rank_fn) in enumerate(variants, start=2):
        logger.info(f"  Variant {i}/6: {name} ...")
        ranks_variant = rank_fn()
        row = {
            "variant": name,
            "overall_rho": _spearman_rho(ranks_vanilla, ranks_variant),
        }
        for region, rho in _spearman_per_region(ranks_vanilla, ranks_variant, lsoa_region).items():
            row[f"{region}_rho"] = rho
        rows.append(row)

    logger.info("Ablation study complete.")
    return pd.DataFrame(rows)


def save_ablation_results(results_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "ablation_results.csv"
    results_df.to_csv(out_path, index=False)
    logger.info(f"Ablation results saved to {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    master_df = pd.read_csv("data/master_table.csv")
    artifacts = load_or_compute_artifacts(master_df, "data/artifacts/")
    results = run_ablation(master_df, artifacts)
    save_ablation_results(results)
    print(results.to_string(index=False))
