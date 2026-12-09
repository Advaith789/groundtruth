"""Free baselines on the hydraulic rig: FMEA rules and kNN, dev and test splits.

Fitting (thresholds, kNN neighbours, scaling) uses dev only. Test numbers here are
baselines, not the agent's held-out evaluation, so printing them costs nothing.
"""

from groundtruth.hydraulic.baselines import knn_fit_predict, rules_predict, score
from groundtruth.hydraulic.data import COMPONENTS, connect, load_cases


def show(name: str, s: dict) -> None:
    comps = "  ".join(f"{c} {s[c]:.0%}" for c in COMPONENTS)
    print(f"  {name:12} n={s['n']:4}  exact set {s['exact_set']:.0%}   per component: {comps}")


def main() -> None:
    con = connect()
    dev, test = load_cases(con, "dev"), load_cases(con, "test")
    for split, cases in (("dev", dev), ("test", test)):
        print(f"{split}:")
        show("FMEA rules", score([rules_predict(con, c) for c in cases], cases))
        if split == "test":
            show("kNN (k=5)", score(knn_fit_predict(con, dev, cases), cases))


if __name__ == "__main__":
    main()
