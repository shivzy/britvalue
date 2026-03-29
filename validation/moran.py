"""
validation/moran.py — Moran's I spatial autocorrelation analysis.

Computes Moran's I on:
  - Raw closeness coefficients C_i (before spatial smoothing)
  - Spatially-smoothed coefficients C_i_SA (after spatial smoothing)

Uses the precomputed Queen contiguity spatial weights matrix from artifacts.

Outputs: validation/outputs/morans_i.csv
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import scipy.sparse
from scipy.stats import norm

from config import ALPHA
from sa_topsis import SATopsissArtifacts, load_or_compute_artifacts

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("validation/outputs")


def morans_i(
    values: np.ndarray,
    W: scipy.sparse.csr_matrix,
) -> Tuple[float, float]:
    """
    Compute Moran's I statistic and two-tailed p-value (normal approximation).

    Parameters
    ----------
    values : np.ndarray, shape (n,)
    W : scipy.sparse.csr_matrix, shape (n, n) — row-normalised weights

    Returns
    -------
    I : float  — Moran's I statistic
    p_value : float — two-tailed p-value
    """
    n = len(values)
    z = values - values.mean()

    S0 = float(W.sum())
    if S0 == 0:
        return float("nan"), float("nan")

    Wz = W.dot(z)
    num = float(z @ Wz)
    den = float(z @ z)
    if den == 0:
        return float("nan"), float("nan")

    I = (n / S0) * (num / den)
    E_I = -1.0 / (n - 1)

    # Variance under normality (Cliff & Ord, 1981)
    S1 = float(0.5 * (W + W.T).power(2).sum())
    row_sums = np.array(W.sum(axis=1)).ravel()
    col_sums = np.array(W.sum(axis=0)).ravel()
    S2 = float(np.sum((row_sums + col_sums) ** 2))

    S0_sq = S0 * S0
    m2 = float(z @ z) / n
    m4 = float(np.sum(z ** 4)) / n
    b2 = m4 / (m2 ** 2) if m2 != 0 else 3.0

    A = n * ((n * n - 3 * n + 3) * S1 - n * S2 + 3 * S0_sq)
    B = b2 * ((n * n - n) * S1 - 2 * n * S2 + 6 * S0_sq)
    C = (n - 1) * (n - 2) * (n - 3) * S0_sq

    Var_I = (A - B) / C - E_I ** 2
    if Var_I <= 0:
        return I, float("nan")

    z_score = (I - E_I) / np.sqrt(Var_I)
    p_value = 2.0 * (1.0 - norm.cdf(abs(z_score)))
    return float(I), float(p_value)


def _compute_closeness_coefficients(
    master_df: pd.DataFrame,
    artifacts: SATopsissArtifacts,
    alpha: float = ALPHA,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute raw C_i and smoothed C_i_SA under equal weights."""
    criteria_keys = artifacts.criteria_keys
    n_criteria = len(criteria_keys)
    n_lsoas = artifacts.normalized_matrix.shape[0]
    w = np.ones(n_criteria, dtype=np.float64) / n_criteria

    R = artifacts.normalized_matrix.copy()
    null_mask = np.isnan(R)
    row_weights = np.where(null_mask, 0.0, w)
    row_weight_sums = row_weights.sum(axis=1, keepdims=True)
    row_weight_sums[row_weight_sums == 0.0] = 1.0
    row_weights = row_weights / row_weight_sums
    V = np.where(null_mask, 0.0, R) * row_weights

    pis = np.array([artifacts.bounds[k]["pis"] for k in criteria_keys]) * w
    nis = np.array([artifacts.bounds[k]["nis"] for k in criteria_keys]) * w
    V = np.clip(V, np.minimum(pis, nis), np.maximum(pis, nis))

    d_plus = np.zeros(n_lsoas, dtype=np.float64)
    d_minus = np.zeros(n_lsoas, dtype=np.float64)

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

    denom = d_plus + d_minus
    denom[denom == 0.0] = 1e-10
    C = d_minus / denom

    neighbour_sums = np.array(artifacts.W.sum(axis=1)).ravel()
    C_sa = alpha * C + (1.0 - alpha) * artifacts.W.dot(C)
    C_sa[neighbour_sums == 0.0] = C[neighbour_sums == 0.0]

    return C, C_sa


def run_morans_i(
    master_df: pd.DataFrame,
    artifacts: SATopsissArtifacts,
) -> pd.DataFrame:
    """Compute Moran's I for raw C_i and smoothed C_i_SA."""
    logger.info("Computing Moran's I ...")

    C, C_sa = _compute_closeness_coefficients(master_df, artifacts)

    I_raw, p_raw = morans_i(C, artifacts.W)
    logger.info(f"  Raw C_i:       I = {I_raw:.6f}, p = {p_raw:.4e}")

    I_smoothed, p_smoothed = morans_i(C_sa, artifacts.W)
    logger.info(f"  Smoothed C_sa: I = {I_smoothed:.6f}, p = {p_smoothed:.4e}")

    results = pd.DataFrame([
        {"variable": "C_i (raw closeness coefficient)",
         "morans_i": I_raw, "p_value": p_raw},
        {"variable": "C_i_SA (spatially-smoothed closeness coefficient)",
         "morans_i": I_smoothed, "p_value": p_smoothed},
    ])

    logger.info("Moran's I computation complete.")
    return results


def save_morans_i_results(results_df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "morans_i.csv"
    results_df.to_csv(out_path, index=False)
    logger.info(f"Moran's I results saved to {out_path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    master_df = pd.read_csv("data/master_table.csv")
    artifacts = load_or_compute_artifacts(master_df, "data/artifacts/")
    results = run_morans_i(master_df, artifacts)
    save_morans_i_results(results)
    print(results.to_string(index=False))
