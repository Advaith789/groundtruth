import pytest

from groundtruth.trust.consistency import agreement, pass_hat_k


def _d(*comps):
    return {"components": list(comps)}


def test_agreement_ignores_component_order():
    ans, share = agreement([_d("comp1", "comp2"), _d("comp2", "comp1"), _d("comp3")])
    assert ans == ("comp1", "comp2") and share == pytest.approx(2 / 3)


def test_missing_diagnosis_is_its_own_answer():
    ans, share = agreement([None, None, _d()])
    assert ans == ("<no answer>",) and share == pytest.approx(2 / 3)


def test_pass_hat_k():
    assert pass_hat_k(5, 5, 5) == 1.0
    assert pass_hat_k(5, 4, 5) == 0.0
    assert pass_hat_k(5, 4, 1) == pytest.approx(0.8)
    assert pass_hat_k(5, 3, 2) == pytest.approx(3 / 10)
