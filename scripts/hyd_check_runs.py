"""Trust checks on saved hydraulic agent runs. No API calls.

    python scripts/hyd_check_runs.py                 # latest runs/hyd-* folder
    python scripts/hyd_check_runs.py runs/hyd-<stamp> -v
"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from groundtruth.config import RUNS_DIR
from groundtruth.eval.metrics import exact_match
from groundtruth.eval.report import summarize
from groundtruth.hydraulic.baselines import rules_predict
from groundtruth.hydraulic.data import connect, load_cases
from groundtruth.hydraulic.trust import check_grounding, check_rules


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else max(
        (p for p in RUNS_DIR.iterdir() if p.is_dir() and p.name.startswith("hyd-")),
        key=lambda p: p.name)

    con = connect()
    cases = {c.case_id: c for c in load_cases(con)}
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
            rows.append({"run": run, "case": case, "correct": correct,
                         "flagged": bool(reasons or r.notes) or not d,
                         "grounding": g, "reasons": reasons, "notes": r.notes})
            out.write(json.dumps({"case_id": run["case_id"], "run_index": run["run_index"],
                                  "correct": correct, "grounding": asdict(g),
                                  "rule_violations": r.violations, "notes": r.notes}) + "\n")
            if args.verbose:
                print(f"{run['case_id']} run{run['run_index']} label={list(case.label)} "
                      f"pred={d['components'] if d else None} correct={correct}")
                for reason in reasons + r.notes:
                    print(f"   - {reason}")
    summarize(rows, run_dir, lambda c: rules_predict(con, c))


if __name__ == "__main__":
    main()
