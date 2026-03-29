"""
sa_topsis.py — Spatially-Aware TOPSIS engine.

Offline precomputation (run once at startup):
  - Criterion-adaptive normalisation (Innovation 1)
  - Criterion-adaptive ideal/anti-ideal bounds (Innovation 2)
  - Regional Mahalanobis covariance matrices (Innovation 3)
  - Queen contiguity spatial weights matrix (Innovation 4)

Per-request ranking: sa_topsis_rank()
Artifact persistence: save_artifacts(), load_artifacts(), load_or_compute_artifacts()
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import geopandas as gpd
import libpysal.weights
import numpy as np
import pandas as pd
import scipy.sparse
from scipy.stats import rankdata, skew

from config import (
    ALPHA,
    CONDITION_THRESHOLD,
    CRITERIA_META,
    RIDGE_EPSILON,
    SKEWNESS_THRESHOLD,
)

logger = logging.getLogger(__name__)

# Path to LSOA boundary GeoJSON
GEOJSON_PATH = (
    "data/Lower_layer_Super_Output_Areas_December_2021_Boundaries_EW_BSC_V4_"
    "6894679968818356315.geojson"
)

# ---------------------------------------------------------------------------
# Dataclass
# ---------------------------------------------------------------------------

@dataclass
class SATopsissArtifacts:
    """All weight-independent precomputed artifacts for SA-TOPSIS."""

    # Ordered list of criterion keys matching matrix column order
    criteria_keys: List[str]

    # Innovation 1: normalisation method per criterion
    # {"criterion": {"method": "vector"|"percentile_rank",
    #                "norm": float|None, "ranks": np.ndarray|None, "m": int|None}}
    norm_params: Dict[str, dict]

    # Pre-normalised decision matrix, shape (n_lsoas, n_criteria)
    # Rows ordered by lsoa_index; columns ordered by criteria_keys
    # np.nan where master table value was null
    normalized_matrix: np.ndarray

    # Innovation 2: ideal and anti-ideal bounds per criterion (post-normalisation)
    # {"criterion": {"pis": float, "nis": float}}
    bounds: Dict[str, dict]

    # Innovation 3: inverse covariance matrix per region, shape (n_criteria, n_criteria)
    inv_cov: Dict[str, np.ndarray]

    # Innovation 3: national fallback inverse covariance matrix
    inv_cov_national: np.ndarray

    # Region label per LSOA row, aligned with normalized_matrix rows
    region_labels: np.ndarray  # dtype str, shape (n_lsoas,)

    # Innovation 4: sparse row-normalised Queen contiguity matrix
    W: scipy.sparse.csr_matrix  # shape (n_lsoas, n_lsoas)

    # lsoa_code -> integer row index in normalized_matrix and W
    lsoa_index: Dict[str, int]

    # Skewness values per criterion (stored for reporting/interpretability)
    skewness: Dict[str, float]


# ---------------------------------------------------------------------------
# Offline precomputation
# ---------------------------------------------------------------------------

def precompute_artifacts(master_df: pd.DataFrame) -> SATopsissArtifacts:
    """
    Compute all weight-independent SA-TOPSIS artifacts from the master table.

    Called once at server startup. Takes ~30 seconds on first run.
    """
    logger.info("Starting SA-TOPSIS artifact precomputation ...")

    # Determine active criteria: keys in CRITERIA_META that are columns in master_df
    criteria_keys = [k for k in CRITERIA_META if k in master_df.columns]
    n_criteria = len(criteria_keys)
    n_lsoas = len(master_df)

    logger.info(f"Active criteria: {n_criteria}, LSOAs: {n_lsoas}")

    # Build lsoa_index: lsoa_code -> row index (preserving master_df row order)
    lsoa_codes = master_df["lsoa_code"].tolist()
    lsoa_index: Dict[str, int] = {code: i for i, code in enumerate(lsoa_codes)}

    # Region labels aligned with rows
    region_labels = master_df["region"].fillna("Unknown").to_numpy(dtype=str)

    # -----------------------------------------------------------------------
    # Innovation 1 & 2: normalisation + bounds per criterion
    # -----------------------------------------------------------------------
    skewness_dict: Dict[str, float] = {}
    norm_params: Dict[str, dict] = {}
    bounds: Dict[str, dict] = {}
    normalized_matrix = np.full((n_lsoas, n_criteria), np.nan, dtype=np.float64)

    for col_idx, key in enumerate(criteria_keys):
        direction = CRITERIA_META[key]["direction"]
        raw = master_df[key].to_numpy(dtype=np.float64)

        # For cost criteria, negate so that "higher = better" uniformly
        # We work in the "benefit" space throughout normalisation
        if direction == "cost":
            values = -raw
        else:
            values = raw.copy()

        # Valid (non-null) mask
        valid_mask = ~np.isnan(values)
        valid_values = values[valid_mask]

        if len(valid_values) == 0:
            logger.warning(f"Criterion {key} has no valid values -- skipping")
            skewness_dict[key] = 0.0
            norm_params[key] = {"method": "vector", "norm": 1.0, "ranks": None, "m": None}
            bounds[key] = {"pis": 0.0, "nis": 0.0}
            continue

        # Compute Fisher skewness (bias=False)
        sk = float(skew(valid_values, bias=False))
        skewness_dict[key] = sk

        # Select normalisation method
        if abs(sk) <= SKEWNESS_THRESHOLD:
            # Vector normalisation: r_ij = x_ij / sqrt(sum(x^2))
            norm_val = float(np.sqrt(np.sum(valid_values ** 2)))
            if norm_val == 0:
                norm_val = 1.0
            normalised_valid = valid_values / norm_val
            norm_params[key] = {
                "method": "vector",
                "norm": norm_val,
                "ranks": None,
                "m": None,
            }
        else:
            # Percentile-rank normalisation: r_ij = rank(x_ij) / m
            m = len(valid_values)
            ranks = rankdata(valid_values, method="average")
            normalised_valid = ranks / m
            norm_params[key] = {
                "method": "percentile_rank",
                "norm": None,
                "ranks": ranks,
                "m": m,
            }

        # Write normalised values back into the full column (nulls stay NaN)
        col = np.full(n_lsoas, np.nan, dtype=np.float64)
        col[valid_mask] = normalised_valid
        normalized_matrix[:, col_idx] = col

        # Compute PIS / NIS bounds (Innovation 2)
        if abs(sk) <= SKEWNESS_THRESHOLD:
            pis = float(np.nanmax(col))
            nis = float(np.nanmin(col))
        else:
            pis = float(np.nanpercentile(col, 95))
            nis = float(np.nanpercentile(col, 5))

        # In benefit space: pis > nis always
        # (cost criteria were negated, so this holds)
        bounds[key] = {"pis": pis, "nis": nis}

    logger.info("Normalisation and bounds computed.")

    # -----------------------------------------------------------------------
    # Innovation 3: regional inverse covariance matrices
    # -----------------------------------------------------------------------
    inv_cov: Dict[str, np.ndarray] = {}
    unique_regions = [r for r in np.unique(region_labels) if r != "Unknown"]

    for region in unique_regions:
        mask = region_labels == region
        subset = normalized_matrix[mask]  # (n_region, n_criteria)

        # Fill NaN with column mean before covariance
        subset_filled = _fill_nan_with_col_mean(subset)

        if subset_filled.shape[0] <= n_criteria:
            logger.warning(
                f"Region '{region}' has only {subset_filled.shape[0]} LSOAs "
                f"(<= {n_criteria} criteria) -- using national fallback"
            )
            inv_cov[region] = None  # placeholder; replaced after national is computed
            continue

        S = np.cov(subset_filled.T)  # (n_criteria, n_criteria)
        cond = np.linalg.cond(S)
        if cond > CONDITION_THRESHOLD:
            logger.warning(
                f"Region '{region}' covariance condition number {cond:.2e} > "
                f"{CONDITION_THRESHOLD:.0e} -- applying ridge regularisation"
            )
            S = S + RIDGE_EPSILON * np.eye(n_criteria)
        inv_cov[region] = np.linalg.inv(S)

    # National fallback
    national_filled = _fill_nan_with_col_mean(normalized_matrix)
    S_national = np.cov(national_filled.T)
    cond_national = np.linalg.cond(S_national)
    if cond_national > CONDITION_THRESHOLD:
        logger.warning(
            f"National covariance condition number {cond_national:.2e} -- applying ridge"
        )
        S_national = S_national + RIDGE_EPSILON * np.eye(n_criteria)
    inv_cov_national = np.linalg.inv(S_national)

    # Replace None placeholders with national fallback
    for region in list(inv_cov.keys()):
        if inv_cov[region] is None:
            inv_cov[region] = inv_cov_national

    logger.info("Regional covariance matrices computed.")

    # -----------------------------------------------------------------------
    # Innovation 4: Queen contiguity spatial weights matrix
    # -----------------------------------------------------------------------
    W = _build_spatial_weights(lsoa_codes, lsoa_index)
    logger.info("Spatial weights matrix built.")

    artifacts = SATopsissArtifacts(
        criteria_keys=criteria_keys,
        norm_params=norm_params,
        normalized_matrix=normalized_matrix,
        bounds=bounds,
        inv_cov=inv_cov,
        inv_cov_national=inv_cov_national,
        region_labels=region_labels,
        W=W,
        lsoa_index=lsoa_index,
        skewness=skewness_dict,
    )

    logger.info("Artifact precomputation complete.")
    return artifacts


def _fill_nan_with_col_mean(matrix: np.ndarray) -> np.ndarray:
    """Replace NaN values with column means (for covariance computation)."""
    result = matrix.copy()
    col_means = np.nanmean(result, axis=0)
    # Guard against all-NaN columns
    col_means = np.where(np.isnan(col_means), 0.0, col_means)
    nan_mask = np.isnan(result)
    result[nan_mask] = np.take(col_means, np.where(nan_mask)[1])
    return result


def _build_spatial_weights(
    lsoa_codes: List[str], lsoa_index: Dict[str, int]
) -> scipy.sparse.csr_matrix:
    """
    Build a row-normalised Queen contiguity sparse matrix from the LSOA GeoJSON.

    W[i, j] = 1 / |N(i)| for each neighbour j of LSOA i.
    LSOAs with zero neighbours get a zero row.
    """
    n = len(lsoa_codes)

    logger.info(f"Loading GeoJSON from {GEOJSON_PATH} ...")
    gdf = gpd.read_file(GEOJSON_PATH)

    # Align GeoDataFrame to master_df row order using LSOA21CD as join key
    gdf = gdf.set_index("LSOA21CD")
    gdf = gdf.reindex(lsoa_codes)  # align to master_df order; missing -> NaN geometry

    logger.info("Building Queen contiguity weights ...")
    queen = libpysal.weights.Queen.from_dataframe(
        gdf.reset_index(), ids="LSOA21CD", silence_warnings=True
    )

    # Build sparse CSR matrix
    rows, cols, data = [], [], []
    for i, code in enumerate(lsoa_codes):
        if code in queen.neighbors:
            neighbours = queen.neighbors[code]
            if len(neighbours) > 0:
                w = 1.0 / len(neighbours)
                for nb_code in neighbours:
                    j = lsoa_index.get(nb_code)
                    if j is not None:
                        rows.append(i)
                        cols.append(j)
                        data.append(w)

    W = scipy.sparse.csr_matrix(
        (data, (rows, cols)), shape=(n, n), dtype=np.float64
    )
    logger.info(f"Spatial weights matrix: {W.nnz} non-zeros, shape {W.shape}")
    return W


# ---------------------------------------------------------------------------
# Artifact serialisation
# ---------------------------------------------------------------------------

def save_artifacts(artifacts: SATopsissArtifacts, path: str) -> None:
    """
    Serialise artifacts to disk under `path/`.

    Layout (design Section 1.3):
      skewness.json
      norm_params.pkl
      bounds.json
      normalized_matrix.npy
      inv_cov_matrices.npz
      lsoa_region.json
      spatial_weights.npz
      lsoa_index.json
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)

    # skewness.json
    with open(p / "skewness.json", "w") as f:
        json.dump(artifacts.skewness, f)

    # norm_params.pkl -- contains numpy arrays (ranks), so pickle is appropriate
    with open(p / "norm_params.pkl", "wb") as f:
        pickle.dump(artifacts.norm_params, f)

    # bounds.json
    with open(p / "bounds.json", "w") as f:
        json.dump(artifacts.bounds, f)

    # normalized_matrix.npy
    np.save(str(p / "normalized_matrix.npy"), artifacts.normalized_matrix)

    # inv_cov_matrices.npz -- store each region matrix + national
    # Region names may contain spaces; encode as underscores with a prefix
    inv_cov_data = {}
    for k, v in artifacts.inv_cov.items():
        safe_key = "region__" + k.replace(" ", "_")
        inv_cov_data[safe_key] = v
    inv_cov_data["__national__"] = artifacts.inv_cov_national
    np.savez(str(p / "inv_cov_matrices.npz"), **inv_cov_data)

    # lsoa_region.json -- {lsoa_code: region_name}
    lsoa_region_dict = {
        code: str(artifacts.region_labels[i])
        for code, i in artifacts.lsoa_index.items()
    }
    with open(p / "lsoa_region.json", "w") as f:
        json.dump(lsoa_region_dict, f)

    # spatial_weights.npz -- sparse CSR matrix
    scipy.sparse.save_npz(str(p / "spatial_weights.npz"), artifacts.W)

    # lsoa_index.json
    with open(p / "lsoa_index.json", "w") as f:
        json.dump(artifacts.lsoa_index, f)

    # criteria_keys.json (needed for load)
    with open(p / "criteria_keys.json", "w") as f:
        json.dump(artifacts.criteria_keys, f)

    logger.info(f"Artifacts saved to {path}")


def load_artifacts(path: str) -> SATopsissArtifacts:
    """Load precomputed artifacts from disk."""
    p = Path(path)

    with open(p / "skewness.json") as f:
        skewness = json.load(f)

    with open(p / "norm_params.pkl", "rb") as f:
        norm_params = pickle.load(f)

    with open(p / "bounds.json") as f:
        bounds = json.load(f)

    normalized_matrix = np.load(str(p / "normalized_matrix.npy"))

    inv_cov_npz = np.load(str(p / "inv_cov_matrices.npz"))
    inv_cov: Dict[str, np.ndarray] = {}
    inv_cov_national = None
    for key in inv_cov_npz.files:
        if key == "__national__":
            inv_cov_national = inv_cov_npz[key]
        else:
            # Reverse the region key encoding: "region__North_East" -> "North East"
            region_name = key.replace("region__", "").replace("_", " ")
            inv_cov[region_name] = inv_cov_npz[key]

    with open(p / "lsoa_region.json") as f:
        lsoa_region_dict: Dict[str, str] = json.load(f)

    W = scipy.sparse.load_npz(str(p / "spatial_weights.npz"))

    with open(p / "lsoa_index.json") as f:
        lsoa_index: Dict[str, int] = {k: int(v) for k, v in json.load(f).items()}

    with open(p / "criteria_keys.json") as f:
        criteria_keys: List[str] = json.load(f)

    # Reconstruct region_labels array aligned with lsoa_index
    n_lsoas = len(lsoa_index)
    region_labels = np.empty(n_lsoas, dtype=object)
    for code, idx in lsoa_index.items():
        region_labels[idx] = lsoa_region_dict.get(code, "Unknown")
    region_labels = region_labels.astype(str)

    logger.info(f"Artifacts loaded from {path}")
    return SATopsissArtifacts(
        criteria_keys=criteria_keys,
        norm_params=norm_params,
        normalized_matrix=normalized_matrix,
        bounds=bounds,
        inv_cov=inv_cov,
        inv_cov_national=inv_cov_national,
        region_labels=region_labels,
        W=W,
        lsoa_index=lsoa_index,
        skewness=skewness,
    )


# ---------------------------------------------------------------------------
# MD5 staleness check + load-or-compute
# ---------------------------------------------------------------------------

def _md5_of_file(filepath: str) -> str:
    """Compute MD5 hex digest of a file."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_or_compute_artifacts(
    master_df: pd.DataFrame,
    path: str,
    master_csv_path: str = "data/master_table.csv",
) -> SATopsissArtifacts:
    """
    Load artifacts from disk if they exist and are fresh; otherwise recompute.

    Staleness is detected by comparing the MD5 hash of master_table.csv against
    a stored hash file at `path/master_hash.txt`.
    """
    p = Path(path)
    hash_file = p / "master_hash.txt"
    criteria_keys_file = p / "criteria_keys.json"

    current_hash = _md5_of_file(master_csv_path) if os.path.exists(master_csv_path) else ""

    artifacts_exist = (
        (p / "skewness.json").exists()
        and (p / "norm_params.pkl").exists()
        and (p / "normalized_matrix.npy").exists()
        and (p / "inv_cov_matrices.npz").exists()
        and (p / "spatial_weights.npz").exists()
        and (p / "lsoa_index.json").exists()
        and criteria_keys_file.exists()
    )

    if artifacts_exist and hash_file.exists():
        stored_hash = hash_file.read_text().strip()
        if stored_hash == current_hash:
            logger.info("Artifacts are fresh -- loading from disk.")
            return load_artifacts(path)
        else:
            logger.info("Master table has changed -- recomputing artifacts.")
    else:
        logger.info("Artifacts not found -- computing for the first time.")

    artifacts = precompute_artifacts(master_df)
    save_artifacts(artifacts, path)

    # Store hash
    p.mkdir(parents=True, exist_ok=True)
    hash_file.write_text(current_hash)

    return artifacts


# ---------------------------------------------------------------------------
# Per-request ranking (Task 4 -- stub placeholder)
# ---------------------------------------------------------------------------

def sa_topsis_rank(
    master_df: pd.DataFrame,
    weights: Dict[str, float],
    artifacts: SATopsissArtifacts,
    alpha: float = ALPHA,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute SA-TOPSIS Opportunity Scores for all LSOAs.

    Parameters
    ----------
    master_df : pd.DataFrame
        Master table (one row per LSOA, same row order as artifacts).
    weights : Dict[str, float]
        Raw criterion weights from the user (may be empty or all-zero).
    artifacts : SATopsissArtifacts
        Precomputed offline artifacts from precompute_artifacts().
    alpha : float
        Spatial smoothing parameter (default 0.75, fixed system constant).

    Returns
    -------
    ranked_df : pd.DataFrame
        Full master table with topsis_score, topsis_rank, criteria_available columns,
        sorted by topsis_rank ascending.
    partial_df : pd.DataFrame
        Subset of ranked_df where criteria_available < n_active (partially scored LSOAs).
    """
    criteria_keys = artifacts.criteria_keys

    # ------------------------------------------------------------------
    # Step 1: Resolve active criteria and weight vector
    # ------------------------------------------------------------------
    # Active = weight > 0 AND present in CRITERIA_META AND present in artifacts
    active_keys = [
        k for k in criteria_keys
        if k in CRITERIA_META and weights.get(k, 0.0) > 0.0
    ]

    # Fall back to equal weights across all criteria if nothing is active
    if not active_keys:
        active_keys = list(criteria_keys)
        w_raw = np.ones(len(active_keys), dtype=np.float64)
    else:
        w_raw = np.array([weights[k] for k in active_keys], dtype=np.float64)

    # Normalise weight vector to sum to 1
    w_sum = w_raw.sum()
    if w_sum == 0.0:
        w = np.ones(len(active_keys), dtype=np.float64) / len(active_keys)
    else:
        w = w_raw / w_sum

    n_active = len(active_keys)

    # Column indices into normalized_matrix for active criteria
    key_to_col = {k: i for i, k in enumerate(criteria_keys)}
    active_indices = np.array([key_to_col[k] for k in active_keys], dtype=np.intp)

    # ------------------------------------------------------------------
    # Step 2: Weighted normalised matrix with per-row null handling
    # ------------------------------------------------------------------
    # Extract active columns — shape (n_lsoas, n_active), may contain np.nan
    R = artifacts.normalized_matrix[:, active_indices]  # (n_lsoas, n_active)

    null_mask = np.isnan(R)  # True where data is missing

    # Per-row weight re-normalisation over non-null criteria
    row_weights = np.where(null_mask, 0.0, w)  # zero out null columns
    row_weight_sums = row_weights.sum(axis=1, keepdims=True)
    row_weight_sums[row_weight_sums == 0.0] = 1.0  # guard: all-null row
    row_weights = row_weights / row_weight_sums     # re-normalise per row

    # Replace nulls with 0 before multiplication
    R_filled = np.where(null_mask, 0.0, R)

    # Weighted normalised matrix
    V = R_filled * row_weights  # (n_lsoas, n_active)

    # Track how many active criteria each LSOA was scored on
    criteria_available = (~null_mask).sum(axis=1).astype(np.int32)  # (n_lsoas,)

    # ------------------------------------------------------------------
    # Step 3: Weighted PIS / NIS vectors and clamping
    # ------------------------------------------------------------------
    pis_raw = np.array([artifacts.bounds[k]["pis"] for k in active_keys])
    nis_raw = np.array([artifacts.bounds[k]["nis"] for k in active_keys])

    # Weight the ideal points using the global (not per-row) weight vector
    pis = pis_raw * w  # (n_active,)
    nis = nis_raw * w

    # Clamp V to [min(pis,nis), max(pis,nis)] per column
    col_lo = np.minimum(pis, nis)
    col_hi = np.maximum(pis, nis)
    V = np.clip(V, col_lo, col_hi)

    # ------------------------------------------------------------------
    # Step 4: Mahalanobis distances per region
    # ------------------------------------------------------------------
    n_lsoas = V.shape[0]
    d_plus = np.zeros(n_lsoas, dtype=np.float64)
    d_minus = np.zeros(n_lsoas, dtype=np.float64)

    unique_regions = np.unique(artifacts.region_labels)

    for region in unique_regions:
        mask = artifacts.region_labels == region

        # Select regional or national inverse covariance, sliced to active criteria
        if region in artifacts.inv_cov and artifacts.inv_cov[region] is not None:
            inv_S = artifacts.inv_cov[region][np.ix_(active_indices, active_indices)]
        else:
            inv_S = artifacts.inv_cov_national[np.ix_(active_indices, active_indices)]

        diff_plus = V[mask] - pis    # (n_region, n_active)
        diff_minus = V[mask] - nis

        # Mahalanobis: sqrt( diff @ inv_S @ diff^T ) — vectorised row-wise
        d_plus[mask] = np.sqrt(np.maximum(0.0, np.sum((diff_plus @ inv_S) * diff_plus, axis=1)))
        d_minus[mask] = np.sqrt(np.maximum(0.0, np.sum((diff_minus @ inv_S) * diff_minus, axis=1)))

    # ------------------------------------------------------------------
    # Step 5: Closeness coefficients
    # ------------------------------------------------------------------
    denom = d_plus + d_minus
    denom[denom == 0.0] = 1e-10  # guard degenerate case
    C = d_minus / denom  # (n_lsoas,) in [0, 1]

    # ------------------------------------------------------------------
    # Step 6: Spatial smoothing
    # ------------------------------------------------------------------
    # C_sa = alpha * C + (1 - alpha) * W.dot(C)
    # LSOAs with zero neighbours have a zero row in W, so W.dot(C)[i] == 0.
    # For islands we want C_sa[i] = C[i], so detect and restore.
    neighbour_sums = np.array(artifacts.W.sum(axis=1)).ravel()  # (n_lsoas,)
    smoothed = alpha * C + (1.0 - alpha) * artifacts.W.dot(C)
    zero_neighbour_mask = neighbour_sums == 0.0
    smoothed[zero_neighbour_mask] = C[zero_neighbour_mask]
    C_sa = smoothed

    # ------------------------------------------------------------------
    # Step 7: Assign scores, ranks, and return
    # ------------------------------------------------------------------
    result_df = master_df.copy()
    result_df["topsis_score"] = C_sa
    result_df["criteria_available"] = criteria_available
    result_df["topsis_rank"] = (
        pd.Series(C_sa).rank(ascending=False, method="min").astype(int).values
    )
    result_df = result_df.sort_values("topsis_rank").reset_index(drop=True)

    partial_df = result_df[result_df["criteria_available"] < n_active].copy()

    return result_df, partial_df
