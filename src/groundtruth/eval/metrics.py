"""Scoring against golden labels."""

from collections.abc import Iterable, Sequence


def exact_match(pred: Iterable[str], label: Iterable[str]) -> bool:
    """The predicted component set equals the true set (empty == normal)."""
    return set(pred) == set(label)


def summarize(results: Sequence[tuple[str, tuple[str, ...], tuple[str, ...]]]) -> dict:
    """results: (kind, predicted, label) per case."""
    out: dict = {"n": len(results)}
    if not results:
        return out
    out["exact_match"] = sum(exact_match(p, l) for _, p, l in results) / len(results)
    for kind in ("failure", "normal"):
        sub = [(p, l) for k, p, l in results if k == kind]
        if sub:
            out[f"{kind}_n"] = len(sub)
            out[f"{kind}_exact_match"] = sum(exact_match(p, l) for p, l in sub) / len(sub)
    fails = [(p, l) for k, p, l in results if k == "failure"]
    if fails:
        # Did we at least name one component that really failed?
        out["failure_any_overlap"] = sum(bool(set(p) & set(l)) for p, l in fails) / len(fails)
    normals = [(p, l) for k, p, l in results if k == "normal"]
    if normals:
        out["false_alarm_rate"] = sum(bool(p) for p, _ in normals) / len(normals)
    return out
