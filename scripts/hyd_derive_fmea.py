"""Derive the hydraulic FMEA (sensor signatures per component) from DEV cases only.

For each component: which cycle features separate degraded from healthy cycles, in
which direction, and how reliably (AUC). Features are z-scored against the dev
reference (mean/std over all dev stable cycles), the same scale the agent's tool shows.
The result is copied by hand into src/groundtruth/hydraulic/fmea.py.
"""

import numpy as np

from groundtruth.hydraulic.data import COMPONENTS, connect, feature_matrix, load_cases


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score_pos > score_neg), ties count half."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):                 # average ranks on ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def main() -> None:
    con = connect()
    dev = load_cases(con, "dev")
    X, names = feature_matrix(con, [c.cycle for c in dev])
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    Z = (X - mu) / sd
    sev = [dict(c.severity) for c in dev]
    for comp in COMPONENTS:
        faulty = np.array([s[comp] != "healthy" for s in sev])
        crit = np.array([s[comp] == "critical" for s in sev])
        rows = []
        for j, n in enumerate(names):
            a = auc(Z[faulty, j], Z[~faulty, j])
            d = Z[faulty, j].mean() - Z[~faulty, j].mean()
            rows.append((max(a, 1 - a), n, "up" if a >= 0.5 else "down", d,
                         Z[~faulty, j].mean(), Z[crit, j].mean()))
        rows.sort(reverse=True)
        print(f"\n{comp}: degraded {faulty.sum()} / healthy {(~faulty).sum()} dev cycles")
        print("   AUC  feature            dir   z(healthy) z(critical)")
        for a, n, dr, d, zh, zc in rows[:6]:
            print(f"  {a:.2f}  {n:18} {dr:5} {zh:+8.2f} {zc:+9.2f}")


if __name__ == "__main__":
    main()
