"""
validation/sensitivity.py — Sensitivity analysis for SA-TOPSIS parameters.

Varies one parameter at a time (holding others at default) and computes
Spearman's rho vs the default SA-TOPSIS ranking:

  - Skewness threshold (Innovations 1 & 2): [0.75, 1.0, 1.25, 1.5]
  - Percentile bounds (Innovation 2): [2.5/97.5, 5/95, 10/90]
  - Ridge epsilon (Innovation 3): [1e-8, 1e-6, 1e-4]
  - Spatial smoothing alpha (Innovation 4): [0.5, 0.6, 0.7, 0.8, 0.9]

Outputs: validation/outputs/sensitivity_results.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata, skew, spearmanr

from config import ALPHA, CONDITION_THRESHOLD, CRITERIA_META, RIDGE_EPSILON, SKEWNESS_THRESHOLD
from sa_topsis import SATopsissArtifacts, load_or_compute_artifacts

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("validation/outputs")

DEFAULT_SKEWNESS_THRESHOLD = SKEWNESS_THRESHOLD
DEFAULT_PERCENTILE_BOUNDS = (5.0, 95.0)
DEFAULT_RIDGE_EPSILON = RIDGE_EPSILON
DEFAULT_ALPHA = ALPHA


def _fill_nan(matrix: np.ndarray) -> np.ndarray:
    result = matrix.copy()
    col_means = np.nanmean(result, axis=0)
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_mask = np.isnan(result)
    result[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    return result


def _recompute_inv_cov(
    normalized_matrix: np.ndarray,
    region_labels: np.ndarray,
    ridge_epsilon: float,
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    n_criteria = normalized_matrix.shape[1]

    def _safe_inv(S: np.ndarray) -> np.ndarray:
        if np.linalg.cond(S) > CONDITION_THRESHOLD:
            S = S + ridge_epsilon * np.eye(n_criteria)
        return np.linalg.inv(S)

    inv_cov_national = _safe_inv(np.cov(_fill_nan(normalized_matrix).T))
    inv_cov: Dict[str, np.ndarray] = {}
    for region in np.unique(region_labels):
        mask = region_labels == region
        subset = _fill_nan(normalized_matrix[mask])
        inv_cov[region] = inv_cov_national if subset.shape[0] <= n_criteria else _safe_inv(np.cov(subset.T))
    return inv_cov, inv_cov_national


def _rank_with_params(
    master_df: pd.DataFrame,
    artifacts: SATopsissArtifacts,
    skewness_threshold: float = DEFAULT_SKEWNESS_THRESHOLD,
    percentile_bounds: Tuple[float, float] = DEFAULT_PERCENTILE_BOUNDS,
    ridge_epsilon: float = DEFAULT_RIDGE_EPSILON,
    alpha: float = DEFAULT_ALPHA,
) -> pd.Series:
    """Full SA-TOPSIS with configurable parameters, equal weights."""
    criteria_keys = artifacts.criteria_keys
    n_criteria = len(criteria_keys)
    n_lsoas = artifacts.normalized_matrix.shape[0]
    w = np.ones(n_criteria, dtype=np.float64) / n_criteria
    low_pct, high_pct = percentile_bounds

    # Normalisation
    if skewness_threshold == DEFAULT_SKEWNESS_THRESHOLD:
        R = artifacts.normalized_matrix.copy()
        skewness_dict = artifacts.skewness
    else:
        R = np.full((n_lsoas, n_criteria), np.nan, dtype=np.float64)
        skewness_dict = {}
        for col_idx, key in enumerate(criteria_keys):
            direction = CRITERIA_META[key]["direction"]
            raw = master_df[key].to_numpy(dtype=np.float64)
            values = -raw if direction == "cost" else raw.copy()
            valid_mask = ~np.isnan(values)
            valid_values = values[valid_mask]
            if len(valid_values) == 0:
                skewness_dict[key] = 0.0
                continue
            sk = float(skew(valid_values, bias=False))
            skewness_dict[key] = sk
            col = np.full(n_lsoas, np.nan, dtype=np.float64)
            if abs(sk) <= skewness_threshold:
                norm_val = float(np.sqrt(np.sum(valid_values ** 2))) or 1.0
                col[valid_mask] = valid_values / norm_val
            else:
                col[valid_mask] = rankdata(valid_values, method="average") / len(valid_values)
            R[:, col_idx] = col

    # Bounds
    bounds_changed = (
        skewness_threshold != DEFAULT_SKEWNESS_THRESHOLD
        or percentile_bounds != DEFAULT_PERCENTILE_BOUNDS
    )
    if not bounds_changed:
        pis_raw = np.array([artifacts.bounds[k]["pis"] for k in criteria_keys])
        nis_raw = np.array([artifacts.bounds[k]["nis"] for k in criteria_keys])
    else:
        pis_raw = np.zeros(n_criteria)
        nis_raw = np.zeros(n_criteria)
        for col_idx, key in enumerate(criteria_keys):
            col = R[:, col_idx]
            sk = skewness_dict.get(key, 0.0)
            if abs(sk) <= skewness_threshold:
                pis_raw[col_idx] = float(np.nanmax(col))
                nis_raw[col_idx] = float(np.nanmin(col))
            else:
                pis_raw[col_idx] = float(np.nanpercentile(col, high_pct))
                nis_raw[col_idx] = float(np.nanpercentile(col, low_pct))

    # Weighted normalised matrix
    null_mask = np.isnan(R)
    row_weights = np.where(null_mask, 0.0, w)
    row_weight_sums = row_weights.sum(axis=1, keepdims=True)
    row_weight_sums[row_weight_sums == 0.0] = 1.0
    row_weights = row_weights / row_weight_sums
    V = np.where(null_mask, 0.0, R) * row_weights

    pis = pis_raw * w
    nis = nis_raw * w
    V = np.clip(V, np.minimum(pis, nis), np.maximum(pis, nis))

    # Mahalanobis distances
    d_plus = np.zeros(n_lsoas, dtype=np.float64)
    d_minus = np.zeros(n_lsoas, dtype=np.float64)

    if ridge_epsilon == DEFAULT_RIDGE_EPSILON:
        inv_cov = artifacts.inv_cov
        inv_cov_national = artifacts.inv_cov_national
    else:
        inv_cov, inv_cov_national = _recompute_inv_cov(
            artifacts.normalized_matrix, artifacts.region_labels, ridge_epsilon
        )

    for region in np.unique(artifacts.region_labels):
        mask = artifacts.region_labels == region
        inv_S = (
            inv_cov[region]
            if region in inv_cov and inv_cov[region] is not None
            else inv_cov_national
        )
        diff_plus = V[mask] - pis
        diff_minus = V[mask] - nis
        d_plus[mask] = np.sqrt(np.maximum(0.0, np.sum((diff_plus @ inv_S) * diff_plus, axis=1)))
        d_minus[mask] = np.sqrt(np.maximum(0.0, np.sum((diff_minus @ inv_S) * diff_minus, axis=1)))

    denom = d_plus + d_minus
    denom[denom == 0.0] = 1e-10
    C = d_minus / denom

    neighbour_sums = np.array(artifacts.W.sum(axis=1)).ravel()
    C_sa = alpha * C + (1.0 - alpha) * artifacts.W.dot(C)
    C_sa[neighbour_sums == 0.0] = C[neighbour_sums == 0.0]

    lsoa_codes = list(artifacts.lsoa_index.keys())
    return pd.Series(C_sa, index=lsoa_codes).rank(ascending=False, method="min").astype(int)


def _spearman_rho(ranks_a: pd.Series, ranks_b: pd.Series) -> float:
    common = ranks_a.index.intersection(ranks_b.index)
    if len(common) < 3:
        return float("nan")
    rho, _ = spearmanr(ranks_a.loc[common].values, ranks_b.loc[common].values)
    return float(rho)


def run_sensitivity(
    master_df: pd.DataFrame,
    artifacts: SATopsissArtifacts,
) -> pd.DataFrame:
    """Vary one parameter at a time; return DataFrame of Spearman's rho vs default."""
    logger.info("Running sensitivity analysis ...")
    logger.info("  Computing default SA-TOPSIS ranking ...")
    ranks_default = _rank_with_params(master_df, artifacts)

    rows = []

    for threshold in [0.75, 1.0, 1.25, 1.5]:
        logger.info(f"  skewness_threshold = {threshold} ...")
        rho = _spearman_rho(ranks_default, _rank_with_params(master_df, artifacts, skewness_threshold=threshold))
        rows.append({"parameter": "skewness_threshold", "value": threshold,
                     "is_default": threshold == DEFAULT_SKEWNESS_THRESHOLD, "spearman_rho_vs_default": rho})

    for low_pct, high_pct in [(2.5, 97.5), (5.0, 95.0), (10.0, 90.0)]:
        label = f"{low_pct}/{high_pct}"
        logger.info(f"  percentile_bounds = {label} ...")
        rho = _spearman_rho(ranks_default, _rank_with_params(master_df, artifacts, percentile_bounds=(low_pct, high_pct)))
        rows.append({"parameter": "percentile_bounds", "value": label,
                     "is_default": (low_pct, high_pct) == DEFAULT_PERCENTILE_BOUNDS, "spearman_rho_vs_default": rho})

    for eps in [1e-8, 1e-6, 1e-4]:
        logger.info(f"  ridge_epsilon = {eps:.0e} ...")
        rho = _spearman_rho(ranks_default, _rank_with_params(master_df, artifacts, ridge_epsilon=eps))
        rows.append({"parameter": "ridge_epsilon", "value": eps,
                     "is_default": eps == DEFAULT_RIDGE_EPSILON, "spearman_rho_vs_default": rho})

    for a in [0.5, 0.6, 0.7, 0.8, 0.9]:
        logger.info(f"  alpha = {a} ...")
        rho = _spearman_rho(ranks_default, _rank_with_params(master_df, artifacts, alpha=a))
        rows.append({"parameter": "alpha", "value": a,
                     "is_default": a == DEFAULT_ALPHA, "spearman_rho_vs_default": rho})

    logger.info("Sensitivity analysis complete.")
    return pd.DataFrame(rows)


def save_sensitivity_results(results_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "sensitivity_results.csv"
    results_df.to_csv(out_path, index=False)
    logger.info(f"Sensitivity results saved to {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    master_df = pd.read_csv("data/master_table.csv")
    artifacts = load_or_compute_artifacts(master_df, "data/artifacts/")
    results = run_sensitivity(master_df, artifacts)
    save_sensitivity_results(results)
    print(results.to_string(index=False))
