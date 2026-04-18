"""Vanilla TOPSIS ranking engine — used as validation baseline."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from config import CRITERIA_META
from ahp import ahp_weights  # noqa: F401 — re-exported for backward compatibility

TOPSIS_COLS: Dict[str, str] = {k: v["direction"] for k, v in CRITERIA_META.items()}


def equal_weights(criteria: List[str] = None) -> Dict[str, float]:
    """Return equal weights across all (or selected) criteria."""
    if criteria is None:
        criteria = list(CRITERIA_META.keys())
    w = 1.0 / len(criteria)
    return {c: w for c in criteria}


def topsis_rank(df: pd.DataFrame, weights: Dict[str, float]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Rank LSOAs using standard TOPSIS.

    :param df: master table DataFrame
    :param weights: criterion weights dict (re-normalised internally)
    :return: (ranked_df, excluded_df) sorted best first
    """
    active = {k: v for k, v in weights.items() if k in TOPSIS_COLS and v > 0}
    if not active:
        raise ValueError("No valid TOPSIS columns in weights dict")

    cols = list(active.keys())
    w = np.array([active[c] for c in cols], dtype=float)
    w = w / w.sum()

    mask_complete = df[cols].notnull().all(axis=1)
    complete = df[mask_complete].copy()
    excluded = df[~mask_complete].copy()

    if len(complete) == 0:
        raise ValueError("No complete rows for selected criteria")

    X = complete[cols].values.astype(float)

    norms = np.sqrt((X ** 2).sum(axis=0))
    norms[norms == 0] = 1
    R = X / norms
    V = R * w

    ideal_best  = np.zeros(len(cols))
    ideal_worst = np.zeros(len(cols))
    for i, col in enumerate(cols):
        if TOPSIS_COLS[col] == "benefit":
            ideal_best[i]  = V[:, i].max()
            ideal_worst[i] = V[:, i].min()
        else:
            ideal_best[i]  = V[:, i].min()
            ideal_worst[i] = V[:, i].max()

    d_best  = np.sqrt(((V - ideal_best)  ** 2).sum(axis=1))
    d_worst = np.sqrt(((V - ideal_worst) ** 2).sum(axis=1))

    denom = d_best + d_worst
    denom[denom == 0] = 1e-10
    score = d_worst / denom

    complete["topsis_score"] = score
    complete["topsis_rank"]  = complete["topsis_score"].rank(ascending=False, method="min").astype(int)

    ranked = complete.sort_values("topsis_rank").reset_index(drop=True)
    print(f"Ranked: {len(ranked)} LSOAs | Excluded (nulls): {len(excluded)} LSOAs")
    return ranked, excluded
