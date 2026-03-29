"""
topsis_engine.py — AHP weight derivation + TOPSIS ranking engine.

Usage:
    from topsis_engine import ahp_weights, topsis_rank, equal_weights, CRITERIA_META

    # Default: equal weights across all criteria
    weights = equal_weights()
    result, excluded = topsis_rank(master_df, weights)

    # Option A: direct weights (sliders)
    weights = {"median_price": 0.3, "education_rank": 0.4, "crime_rank": 0.3}
    result, excluded = topsis_rank(master_df, weights)

    # Option B: AHP pairwise matrix -> weights (max 10 criteria)
    criteria = ["median_price", "education_rank", "crime_rank"]
    matrix = [
        [1,   3,   5],
        [1/3, 1,   2],
        [1/5, 1/2, 1],
    ]
    weights, cr = ahp_weights(criteria, matrix)
    result, excluded = topsis_rank(master_df, weights)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from config import CRITERIA_META
from ahp import ahp_weights  # noqa: F401 — re-exported for backward compatibility

# Convenience: just the direction lookup used by TOPSIS
TOPSIS_COLS: Dict[str, str] = {k: v["direction"] for k, v in CRITERIA_META.items()}


# ---------------------------------------------------------------------------
# Equal weights (Un-weighted TOPSIS — default starting state)
# ---------------------------------------------------------------------------

def equal_weights(criteria: List[str] = None) -> Dict[str, float]:
    """
    Return equal weights across all (or selected) criteria.
    This is the default 'no preference' mode per reference [4].
    """
    if criteria is None:
        criteria = list(CRITERIA_META.keys())
    w = 1.0 / len(criteria)
    return {c: w for c in criteria}


# ---------------------------------------------------------------------------
# TOPSIS ranking
# ---------------------------------------------------------------------------

def topsis_rank(
    df: pd.DataFrame,
    weights: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rank LSOAs using TOPSIS.

    Args:
        df:      master_table DataFrame (one row per LSOA)
        weights: dict {column_name: weight}
                 Only columns present in CRITERIA_META are used.
                 Weights are automatically re-normalised to sum to 1.

    Returns:
        (ranked_df, excluded_df)
        ranked_df:   LSOAs with topsis_score and topsis_rank, sorted best first
        excluded_df: LSOAs dropped due to null values in selected criteria
    """
    # Filter to valid active criteria
    active = {k: v for k, v in weights.items()
              if k in TOPSIS_COLS and v > 0}
    if not active:
        raise ValueError("No valid TOPSIS columns in weights dict")

    cols = list(active.keys())
    w = np.array([active[c] for c in cols], dtype=float)
    w = w / w.sum()  # normalise to sum=1

    # Split complete vs excluded (option 1: exclude nulls transparently)
    mask_complete = df[cols].notnull().all(axis=1)
    complete = df[mask_complete].copy()
    excluded = df[~mask_complete].copy()

    if len(complete) == 0:
        raise ValueError("No complete rows for selected criteria")

    X = complete[cols].values.astype(float)

    # Step 1: Vector normalisation
    norms = np.sqrt((X ** 2).sum(axis=0))
    norms[norms == 0] = 1
    R = X / norms

    # Step 2: Weighted normalised matrix
    V = R * w

    # Step 3: Ideal best (A+) and worst (A-)
    ideal_best  = np.zeros(len(cols))
    ideal_worst = np.zeros(len(cols))
    for i, col in enumerate(cols):
        if TOPSIS_COLS[col] == "benefit":
            ideal_best[i]  = V[:, i].max()
            ideal_worst[i] = V[:, i].min()
        else:  # cost
            ideal_best[i]  = V[:, i].min()
            ideal_worst[i] = V[:, i].max()

    # Step 4: Euclidean distances to A+ and A-
    d_best  = np.sqrt(((V - ideal_best)  ** 2).sum(axis=1))
    d_worst = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))

    # Step 5: Closeness coefficient (0=worst, 1=best)
    denom = d_best + d_worst
    denom[denom == 0] = 1e-10
    score = d_worst / denom

    complete["topsis_score"] = score
    complete["topsis_rank"]  = complete["topsis_score"].rank(
        ascending=False, method="min"
    ).astype(int)

    ranked = complete.sort_values("topsis_rank").reset_index(drop=True)

    print(f"Ranked: {len(ranked)} LSOAs | Excluded (nulls): {len(excluded)} LSOAs")
    return ranked, excluded
