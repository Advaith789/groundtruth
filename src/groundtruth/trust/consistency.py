"""Consistency check: do repeated runs on the same case agree?

Sampling agreement is a better confidence signal than the model's own stated
confidence (Xiong et al. 2023; SelfCheckGPT; semantic entropy), but agreement
is not correctness: k runs can agree on the same wrong answer, so we measure
that too. pass^k (tau-bench): the chance that ALL k runs are correct.
"""

from collections import Counter
from math import comb


def answer_key(diagnosis: dict | None) -> tuple:
    """What counts as 'the same answer': the predicted component set (empty = normal)."""
    if not diagnosis:
        return ("<no answer>",)
    return tuple(sorted(diagnosis["components"]))


def agreement(diagnoses: list[dict | None]) -> tuple[tuple, float]:
    """(majority answer, share of runs that gave it)."""
    counts = Counter(answer_key(d) for d in diagnoses)
    answer, n = counts.most_common(1)[0]
    return answer, n / len(diagnoses)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased estimate of P(all k sampled runs correct) from n runs with c correct."""
    if k > n:
        raise ValueError("k > n")
    return comb(c, k) / comb(n, k)
