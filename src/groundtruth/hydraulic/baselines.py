"""Free (no LLM) baselines for the hydraulic rig.

rules: a component is degraded if its primary FMEA signature fires (dev thresholds).
knn:   k-nearest neighbours over every whole-cycle feature plus the signature trace
       seconds, z-scored with dev statistics, fit on dev cycles only.
"""

import numpy as np

from groundtruth.hydraulic.data import COMPONENTS, HydCase, feature_matrix
from groundtruth.hydraulic.fmea import SIGNATURES, feature_value, fires, thresholds

PRIMARY = {c: next(s for s in SIGNATURES if s.component == c) for c in COMPONENTS}


def rules_predict(con, case: HydCase) -> tuple[str, ...]:
    cuts = thresholds(con)
    return tuple(c for c in COMPONENTS
                 if fires(PRIMARY[c], feature_value(con, case.cycle, PRIMARY[c].feature), cuts))


def _trace_cols(con, cycles: list[int]) -> np.ndarray:
    feats = sorted({s.feature for s in SIGNATURES if "@" in s.feature})
    return np.array([[feature_value(con, c, f) for f in feats] for c in cycles])


def knn_fit_predict(con, dev: list[HydCase], cases: list[HydCase], k: int = 5) -> list[tuple[str, ...]]:
    Xd, _ = feature_matrix(con, [c.cycle for c in dev])
    Xd = np.hstack([Xd, _trace_cols(con, [c.cycle for c in dev])])
    X, _ = feature_matrix(con, [c.cycle for c in cases])
    X = np.hstack([X, _trace_cols(con, [c.cycle for c in cases])])
    mu, sd = Xd.mean(0), Xd.std(0)
    sd[sd == 0] = 1
    Zd, Z = (Xd - mu) / sd, (X - mu) / sd
    Yd = np.array([[c in d.label for c in COMPONENTS] for d in dev])
    out = []
    for z in Z:
        nn = np.argsort(((Zd - z) ** 2).sum(1))[:k]
        vote = Yd[nn].mean(0) > 0.5
        out.append(tuple(c for c, v in zip(COMPONENTS, vote) if v))
    return out


def score(preds: list[tuple[str, ...]], cases: list[HydCase]) -> dict:
    n = len(cases)
    out = {"n": n, "exact_set": sum(set(p) == set(c.label) for p, c in zip(preds, cases)) / n}
    for comp in COMPONENTS:
        out[comp] = sum((comp in p) == (comp in c.label) for p, c in zip(preds, cases)) / n
    return out
