"""AHP weight derivation for the ranking engine."""

import numpy as np
from typing import Dict, List, Optional, Tuple

from config import CRITERIA_META, PILLARS, SAATY_RI


def ahp_weights(criteria: List[str], matrix: List[List[float]]) -> Tuple[Dict[str, float], float]:
    """Derive normalised weights from an AHP pairwise comparison matrix.

    :param criteria: list of criterion names (max 10)
    :param matrix: n x n pairwise comparison matrix (Saaty 1-9 scale)
    :return: (weights dict, consistency ratio)
    :raises ValueError: if n > 10
    """
    n = len(criteria)
    if n > 10:
        raise ValueError(
            f"AHP not reliable for n={n} criteria. Select at most 10."
        )

    A = np.array(matrix, dtype=float)
    col_sums = A.sum(axis=0)
    norm = A / col_sums
    priority = norm.mean(axis=1)

    weighted_sum = A @ priority
    lambda_max = float(np.mean(weighted_sum / priority))
    ci = (lambda_max - n) / (n - 1) if n > 1 else 0.0
    ri = SAATY_RI.get(n, 1.49)
    cr = float(ci / ri) if ri > 0 else 0.0

    weights = {criteria[i]: float(priority[i]) for i in range(n)}
    return weights, cr


def derive_pillar_weights(matrix_5x5: List[List[float]]) -> Tuple[Dict[str, float], float]:
    """Derive pillar weights from a 5x5 AHP matrix.

    :param matrix_5x5: 5x5 pairwise comparison matrix, rows/cols match PILLARS order
    :return: (pillar weights dict, consistency ratio)
    """
    pillar_keys = [p["key"] for p in PILLARS]
    return ahp_weights(pillar_keys, matrix_5x5)


def combine_weights(
    pillar_weights: Optional[Dict[str, float]],
    slider_values: Dict[str, float],
) -> Dict[str, float]:
    """Build the final criterion weight vector from pillar weights and slider values.

    Formula: final_weight[c] = pillar_w[pillar] * (slider[c] / sum_sliders_in_pillar)

    :param pillar_weights: dict of pillar weights, or None for equal pillar weights
    :param slider_values: dict of criterion slider values (0-10)
    :return: normalised criterion weight dict summing to 1.0
    """
    all_criteria = list(CRITERIA_META.keys())
    n_criteria = len(all_criteria)
    n_pillars = len(PILLARS)

    pw = pillar_weights if pillar_weights is not None else {p["key"]: 1.0 / n_pillars for p in PILLARS}

    pillar_criteria: Dict[str, List[str]] = {p["key"]: [] for p in PILLARS}
    for crit_key, meta in CRITERIA_META.items():
        group = meta["group"]
        if group in pillar_criteria:
            pillar_criteria[group].append(crit_key)

    total_slider_sum = sum(slider_values.get(c, 0) for c in all_criteria)
    if total_slider_sum == 0:
        eq = 1.0 / n_criteria
        return {c: eq for c in all_criteria}

    final: Dict[str, float] = {}
    for pillar_key, criteria_in_pillar in pillar_criteria.items():
        if not criteria_in_pillar:
            continue
        p_weight = pw.get(pillar_key, 0.0)
        pillar_slider_sum = sum(slider_values.get(c, 0) for c in criteria_in_pillar)

        if pillar_slider_sum == 0:
            share = 1.0 / len(criteria_in_pillar)
            for c in criteria_in_pillar:
                final[c] = p_weight * share
        else:
            for c in criteria_in_pillar:
                final[c] = p_weight * (slider_values.get(c, 0) / pillar_slider_sum)

    total = sum(final.values())
    if total > 0:
        final = {c: v / total for c, v in final.items()}

    return final
