"""Score the non-LLM error-code baseline on dev and test. No API calls."""

from groundtruth.baselines.rules import learn_mapping, predict
from groundtruth.data.cases import load_cases
from groundtruth.data.load import connect
from groundtruth.eval.metrics import summarize


def main() -> None:
    con = connect()
    dev, test = load_cases(con, "dev"), load_cases(con, "test")
    mapping = learn_mapping(con, dev)
    print("learned mapping (dev only):", mapping)
    for name, cases in (("dev", dev), ("test", test)):
        results = [(c.kind, predict(con, c, mapping), c.label) for c in cases]
        print(f"\n{name}:")
        for k, v in summarize(results).items():
            print(f"  {k:22} {v:.3f}" if isinstance(v, float) else f"  {k:22} {v}")


if __name__ == "__main__":
    main()
