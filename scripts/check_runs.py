"""Run the deterministic trust checks on saved agent runs and summarize. No API calls.

    python scripts/check_runs.py                    # latest run folder
    python scripts/check_runs.py runs/<stamp> -v    # a specific one, per-run detail
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from groundtruth.baselines.rules import learn_mapping, predict
from groundtruth.config import RUNS_DIR
from groundtruth.data.cases import load_cases
from groundtruth.data.load import connect
from groundtruth.eval.metrics import exact_match
from groundtruth.eval.report import summarize
from groundtruth.trust.grounding import check_grounding
from groundtruth.trust.rules import check_rules


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else max(
        (p for p in RUNS_DIR.iterdir() if p.is_dir() and not p.name.startswith("hyd-")),
        key=lambda p: p.name)

    con = connect()
    all_cases = load_cases(con)
    cases = {c.case_id: c for c in all_cases}
    mapping = learn_mapping(con, [c for c in all_cases if c.split == "dev"])

    rows = []
    with open(run_dir / "checks.jsonl", "w") as out:
        for line in open(run_dir / "runs.jsonl"):
            run = json.loads(line)
            case = cases[run["case_id"]]
            d = run.get("diagnosis")
            correct = exact_match(d["components"], case.label) if d else False
            g = check_grounding(run, con, case)
            r = check_rules(run, con, case)
            reasons = g.reasons + r.violations
            flagged = bool(reasons) or not d
            rows.append({"run": run, "case": case, "correct": correct, "flagged": flagged,
                         "grounding": g, "reasons": reasons})
            out.write(json.dumps({"case_id": run["case_id"], "run_index": run["run_index"],
                                  "correct": correct, "flagged": flagged,
                                  "grounding": asdict(g), "rule_violations": r.violations}) + "\n")
            if args.verbose:
                print(f"{run['case_id']} run{run['run_index']} label={list(case.label)} "
                      f"pred={d['components'] if d else None} correct={correct} "
                      f"grounding={g.n_supported}/{g.n_claims} flagged={flagged}")
                for reason in reasons:
                    print(f"   - {reason}")

    summarize(rows, run_dir, lambda c: predict(con, c, mapping))

if __name__ == "__main__":
    main()
