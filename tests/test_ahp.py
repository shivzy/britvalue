"""
Unit tests for ahp.py -- AHP weight derivation.
"""

import pytest
from ahp import ahp_weights, derive_pillar_weights, combine_weights
from config import CRITERIA_META, PILLARS, SAATY_RI


def identity_matrix(n):
    return [[1.0] * n for _ in range(n)]


def consistent_3x3():
    return [
        [1,   3,   9],
        [1/3, 1,   3],
        [1/9, 1/3, 1],
    ]


def consistent_5x5():
    vals = [1, 2, 4, 8, 16]
    return [[vals[i] / vals[j] for j in range(5)] for i in range(5)]


class TestAhpWeights:
    def test_weights_sum_to_one(self):
        criteria = ["a", "b", "c"]
        weights, _ = ahp_weights(criteria, consistent_3x3())
        assert abs(sum(weights.values()) - 1.0) < 1e-9

    def test_equal_matrix_gives_equal_weights(self):
        criteria = ["a", "b", "c"]
        weights, cr = ahp_weights(criteria, identity_matrix(3))
        for w in weights.values():
            assert abs(w - 1/3) < 1e-9
        assert abs(cr) < 1e-9

    def test_cr_consistent_matrix_near_zero(self):
        criteria = ["a", "b", "c"]
        _, cr = ahp_weights(criteria, consistent_3x3())
        assert cr < 0.01

    def test_cr_uses_saaty_ri_for_n5(self):
        criteria = [p["key"] for p in PILLARS]
        _, cr = ahp_weights(criteria, consistent_5x5())
        assert cr < 0.01

    def test_raises_for_n_greater_than_10(self):
        criteria = [f"c{i}" for i in range(11)]
        matrix = [[1.0] * 11 for _ in range(11)]
        with pytest.raises(ValueError, match="not reliable"):
            ahp_weights(criteria, matrix)

    def test_returns_correct_keys(self):
        criteria = ["x", "y"]
        weights, _ = ahp_weights(criteria, [[1, 2], [0.5, 1]])
        assert set(weights.keys()) == {"x", "y"}

    def test_higher_importance_gets_higher_weight(self):
        criteria = ["a", "b"]
        matrix = [[1, 9], [1/9, 1]]
        weights, _ = ahp_weights(criteria, matrix)
        assert weights["a"] > weights["b"]


class TestDerivePillarWeights:
    def test_returns_all_five_pillars(self):
        weights, _ = derive_pillar_weights(consistent_5x5())
        pillar_keys = {p["key"] for p in PILLARS}
        assert set(weights.keys()) == pillar_keys

    def test_weights_sum_to_one(self):
        weights, _ = derive_pillar_weights(consistent_5x5())
        assert abs(sum(weights.values()) - 1.0) < 1e-9

    def test_cr_returned_as_float(self):
        _, cr = derive_pillar_weights(consistent_5x5())
        assert isinstance(cr, float)

    def test_equal_matrix_equal_weights(self):
        weights, _ = derive_pillar_weights(identity_matrix(5))
        for w in weights.values():
            assert abs(w - 0.2) < 1e-9

    def test_uses_saaty_ri_5(self):
        assert SAATY_RI[5] == 1.12


class TestCombineWeights:
    def test_output_keys_match_criteria_meta(self):
        sliders = {c: 5 for c in CRITERIA_META}
        result = combine_weights(None, sliders)
        assert set(result.keys()) == set(CRITERIA_META.keys())

    def test_weights_sum_to_one(self):
        sliders = {c: 5 for c in CRITERIA_META}
        result = combine_weights(None, sliders)
        assert abs(sum(result.values()) - 1.0) < 1e-9

    def test_none_pillar_weights_uses_equal_pillars(self):
        # With equal sliders, criteria within the same pillar should have equal weights.
        # Criteria across pillars may differ because pillars have different sizes.
        sliders = {c: 1 for c in CRITERIA_META}
        result = combine_weights(None, sliders)
        for pillar in PILLARS:
            pillar_criteria = [c for c, m in CRITERIA_META.items() if m["group"] == pillar["key"]]
            vals = [result[c] for c in pillar_criteria]
            assert max(vals) - min(vals) < 1e-9, f"Unequal weights within pillar {pillar['key']}"

    def test_all_zero_sliders_returns_equal_weights(self):
        sliders = {c: 0 for c in CRITERIA_META}
        result = combine_weights(None, sliders)
        n = len(CRITERIA_META)
        for w in result.values():
            assert abs(w - 1.0 / n) < 1e-9

    def test_all_zero_sliders_with_ahp_still_equal(self):
        pillar_keys = [p["key"] for p in PILLARS]
        pw = {k: 1/5 for k in pillar_keys}
        sliders = {c: 0 for c in CRITERIA_META}
        result = combine_weights(pw, sliders)
        n = len(CRITERIA_META)
        for w in result.values():
            assert abs(w - 1.0 / n) < 1e-9

    def test_zero_pillar_sliders_distributes_equally(self):
        sliders = {}
        for c, meta in CRITERIA_META.items():
            sliders[c] = 0 if meta["group"] == "Housing Cost" else 1
        result = combine_weights(None, sliders)
        housing_criteria = [c for c, m in CRITERIA_META.items() if m["group"] == "Housing Cost"]
        housing_weights = [result[c] for c in housing_criteria]
        assert max(housing_weights) - min(housing_weights) < 1e-9

    def test_slider_proportionality_within_pillar(self):
        sliders = {c: 0 for c in CRITERIA_META}
        housing = [c for c, m in CRITERIA_META.items() if m["group"] == "Housing Cost"]
        if len(housing) >= 2:
            sliders[housing[0]] = 2
            sliders[housing[1]] = 1
            result = combine_weights(None, sliders)
            assert abs(result[housing[0]] / result[housing[1]] - 2.0) < 1e-9

    def test_ahp_pillar_weights_scale_criteria(self):
        pillar_keys = [p["key"] for p in PILLARS]
        pw = {k: 0.1 for k in pillar_keys}
        pw["Housing Cost"] = 0.6
        sliders = {c: 1 for c in CRITERIA_META}
        result = combine_weights(pw, sliders)
        housing = [c for c, m in CRITERIA_META.items() if m["group"] == "Housing Cost"]
        deprivation = [c for c, m in CRITERIA_META.items() if m["group"] == "Deprivation"]
        housing_total = sum(result[c] for c in housing)
        deprivation_total = sum(result[c] for c in deprivation)
        assert housing_total > deprivation_total

    def test_missing_slider_keys_treated_as_zero(self):
        all_c = list(CRITERIA_META.keys())
        sliders = {c: 5 for c in all_c[:3]}
        result = combine_weights(None, sliders)
        assert abs(sum(result.values()) - 1.0) < 1e-9
