"""Print the dev-split evidence behind src/groundtruth/fmea.py. No API calls.

Uses DEV cases only. Never point this at the test split.
"""

import statistics as st
from collections import Counter, defaultdict

from groundtruth.agent.tools import CaseTools
from groundtruth.baselines.rules import learn_mapping
from groundtruth.config import SENSORS
from groundtruth.data.cases import load_cases
from groundtruth.data.load import connect


def main() -> None:
    con = connect()
    dev = load_cases(con, "dev")
    print("error code -> component (dev):", learn_mapping(con, dev))

    z: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    n: Counter = Counter()
    for c in dev:
        if c.kind == "failure" and len(c.label) == 1:
            key = c.label[0]
        elif c.kind == "normal":
            key = "normal"
        else:
            continue
        n[key] += 1
        for sensor, v in CaseTools(con, c.machine_id, c.as_of).get_telemetry_summary(24)["sensors"].items():
            if v["z_vs_baseline"] is not None:
                z[key][sensor].append(v["z_vs_baseline"])

    print("\nmedian z of last-24h mean vs 30-day baseline:")
    print(f"{'':8}" + "".join(f"{s:>11}" for s in SENSORS) + "      n")
    for key in ("comp1", "comp2", "comp3", "comp4", "normal"):
        print(f"{key:8}" + "".join(f"{st.median(z[key][s]):>11.2f}" for s in SENSORS) + f"  {n[key]:>5}")


if __name__ == "__main__":
    main()
