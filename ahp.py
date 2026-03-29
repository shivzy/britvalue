"""
ahp.py — AHP weight derivation for Brit-Value.

Provides:
    ahp_weights(criteria, matrix)         — derive weights from a pairwise matrix
    derive_pillar_weights(matrix_5x5)     — derive pillar weights + CR from 5x5 matrix
    combine_weights(pillar_weights, slider_values) — build final criterion weight vector
"""

import numpy as np
from typing import Dict, List, Optional, Tuple

from config import CRITERIA_META, PILLARS, SAATY_RI


# ---------------------------------------------------------------------------
# AHP: derive weights from an arbitrary pairwise comparison matrix
# ---------------------------------------------------------------------------

def ahp_weights(
    criteria: List[str],
    matrix: List[List[float]],
) -> Tuple[Dict[str, float], float]:
    """
    Derive normalised weights from an AHP pairwise comparison matrix.

    Args:
        criteria: list of criterion names, max 10 for valid CR calculation
        matrix:   n x n pairwise comparison matrix (Saaty 1-9 scale)

    Returns:
        weights: dict {criterion: weight}, sums to 1.0
        cr:      Consistency Ratio (should be < 0.1 for valid AHP)

    Raises:
        ValueError: if n > 10
    """
    n = len(criteria)
    if n > 10:
        raise ValueError(
            f"AHP pairwise comparison is not reliable for n={n} criteria. "
            "Select at most 10 criteria for AHP mode, or use direct sliders instead."
        )

    A = np.array(matrix, dtype=float)

    # Column normalisation -> row averaging -> priority vector
    col_sums = A.sum(axis=0)
    norm = A / col_sums
    priority = norm.mean(axis=1)

    # Consistency check
    weighted_sum = A @ priority
    lambda_max = float(np.mean(weighted_sum / priority))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = SAATY_RI.get(n, 1.49)
    cr = float(ci / ri) if ri > 0 else 0.0

    weights = {criteria[i]: float(priority[i]) for i in range(n)}
    return weights, cr


# ---------------------------------------------------------------------------
# Pillar-level AHP: derive pillar weights from a 5x5 matrix
# ---------------------------------------------------------------------------

def derive_pillar_weights(
    matrix_5x5: List[List[float]],
) -> Tuple[Dict[str, float], float]:
    """
    Derive pillar weights from a 5x5 AHP pairwise comparison matrix.

    Args:
        matrix_5x5: 5x5 pairwise comparison matrix (Saaty 1-9 scale).
                    Row/column order matches PILLARS list in config.py.

    Returns:
        weights: dict {pillar_key: weight}, sums to 1.0
        cr:      Consistency Ratio using SAATY_RI[5] = 1.12
    """
    pillar_keys = [p["key"] for p in PILLARS]
    return ahp_weights(pillar_keys, matrix_5x5)


# ---------------------------------------------------------------------------
# Combined weight vector: pillar AHP weights x within-pillar slider shares
# ---------------------------------------------------------------------------

def combine_weights(
    pillar_weights: Optional[Dict[str, float]],
    slider_values: Dict[str, float],
) -> Dict[str, float]:
    """
    Build the final criterion weight vector.

    Formula:
        final_weight[c] = pillar_w[pillar] x (slider[c] / sum_sliders_in_pillar)

    Fallbacks:
        - If pillar_weights is None (AHP collapsed): equal pillar weights (1/5 each).
        - If all sliders in a pillar are 0: distribute pillar weight equally among
          that pillar's criteria.
        - If all sliders across all pillars are 0: equal weights across all criteria
          (un-weighted TOPSIS, per requirement 1.13).

    Args:
        pillar_weights:  dict {pillar_key: weight} or None for equal pillar weights.
        slider_values:   dict {criterion_key: slider_value} (values 0-10).

    Returns:
        dict {criterion_key: final_weight}, sums to 1.0.
    """
    all_criteria = list(CRITERIA_META.keys())
    n_criteria = len(all_criteria)

    # Resolve pillar weights -- equal if AHP is collapsed (None)
    n_pillars = len(PILLARS)
    if pillar_weights is None:
        pw = {p["key"]: 1.0 / n_pillars for p in PILLARS}
    else:
        pw = pillar_weights

    # Group criteria by pillar
    pillar_criteria: Dict[str, List[str]] = {p["key"]: [] for p in PILLARS}
    for crit_key, meta in CRITERIA_META.items():
        group = meta["group"]
        if group in pillar_criteria:
            pillar_criteria[group].append(crit_key)

    # Check global all-zero fallback (requirement 1.13)
    total_slider_sum = sum(slider_values.get(c, 0) for c in all_criteria)
    if total_slider_sum == 0:
        eq = 1.0 / n_criteria
        return {c: eq for c in all_criteria}

    # Build final weights per criterion
    final: Dict[str, float] = {}
    for pillar_key, criteria_in_pillar in pillar_criteria.items():
        if not criteria_in_pillar:
            continue
        p_weight = pw.get(pillar_key, 0.0)
        pillar_slider_sum = sum(slider_values.get(c, 0) for c in criteria_in_pillar)

        if pillar_slider_sum == 0:
            # All sliders in this pillar are 0 -- distribute equally
            share = 1.0 / len(criteria_in_pillar)
            for c in criteria_in_pillar:
                final[c] = p_weight * share
        else:
            for c in criteria_in_pillar:
                final[c] = p_weight * (slider_values.get(c, 0) / pillar_slider_sum)

    # Normalise to sum to 1 (guards against floating-point drift)
    total = sum(final.values())
    if total > 0:
        final = {c: v / total for c, v in final.items()}

    return final
