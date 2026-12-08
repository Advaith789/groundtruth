"""Run the deterministic trust checks on saved agent runs and summarize. No API calls.

    python scripts/check_runs.py                    # latest run folder
    python scripts/check_runs.py runs/<stamp> -v    # a specific one, per-run detail
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from groundtruth.baselines.rules import learn_mapping, predict
from groundtruth.config import RUNS_DIR
from groundtruth.data.cases import load_cases
from groundtruth.data.load import connect
from groundtruth.eval.metrics import exact_match
from groundtruth.trust.consistency import agreement, answer_key, pass_hat_k
from groundtruth.trust.grounding import check_grounding
from groundtruth.trust.rules import check_rules


def pct(a: int, b: int) -> str:
    return f"{a}/{b} ({a / b:.0%})" if b else "0/0"


def reason_type(reason: str) -> str:
    """Collapse a reason to its category, e.g. 'count', 'R2'."""
    m = re.match(r"(R\d)", reason)
    if m:
        return m.group(1)
    m = re.match(r"claim \d+ \((\w+)\): (.*)", reason)
    if not m:
        return reason.split(":")[0]
    detail = m.group(2)
    for key in ("value", "count", "window", "direction", "date", "statement", "never called",
                "wrong source", "missing", "unavailable"):
        if key in detail:
            return f"{m.group(1)}/{key}"
    return f"{m.group(1)}/other"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", nargs="?")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    run_dir = Path(args.run_dir) if args.run_dir else max(
        (p for p in RUNS_DIR.iterdir() if p.is_dir()), key=lambda p: p.name)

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

    n = len(rows)
    ok = [x for x in rows if x["run"]["diagnosis"]]
    print(f"\n=== {run_dir.name}: {n} runs, {len({x['case'].case_id for x in rows})} cases ===")
    print(f"runs with a diagnosis: {pct(len(ok), n)}")
    tok = sum(x["run"]["input_tokens"] + x["run"]["output_tokens"] for x in rows)
    print(f"tokens:                {tok:,} total, {tok // max(n, 1):,} per run")

    # Verify-and-repair: judge the first answer and the repaired answer by golden labels.
    repaired = [x for x in rows if x["run"].get("repairs")]
    if repaired:
        def first(x):
            d0 = x["run"].get("initial_diagnosis") or x["run"]["diagnosis"]
            return exact_match(d0["components"], x["case"].label) if d0 else False
        print(f"\nrepair: {len(repaired)} runs sent back for revision")
        print(f"   accuracy before repair: {pct(sum(first(x) for x in rows), n)}")
        print(f"   accuracy after repair:  {pct(sum(x['correct'] for x in rows), n)}")
        print(f"   wrong -> right: {sum(not first(x) and x['correct'] for x in repaired)}   "
              f"right -> wrong: {sum(first(x) and not x['correct'] for x in repaired)}   "
              f"incomplete: {sum(x['run']['status'] == 'repair_incomplete' for x in rows)}")
        print("   (checks below run on the final answers, which were repaired against them)")

    # Accuracy vs the rule baseline on the same cases.
    print(f"\nagent accuracy:        {pct(sum(x['correct'] for x in rows), n)}")
    ucases = list({x["case"].case_id: x["case"] for x in rows}.values())
    base = sum(exact_match(predict(con, c, mapping), c.label) for c in ucases)
    print(f"rule baseline (same cases): {pct(base, len(ucases))}")

    # Grounding.
    claims = sum(x["grounding"].n_claims for x in rows)
    sup = sum(x["grounding"].n_supported for x in rows)
    print(f"\nclaims supported:      {pct(sup, claims)}")
    print(f"runs with 0 claims:    {sum(x['grounding'].n_claims == 0 for x in rows)}")
    print("most common problems (runs affected):")
    counts = Counter(t for x in rows for t in {reason_type(r) for r in x["reasons"]})
    for t, c in counts.most_common(8):
        print(f"   {c:>4}  {t}")

    # Does flagged line up with wrong?
    t = Counter((x["flagged"], x["correct"]) for x in rows)
    print("\n               correct  wrong")
    print(f"  passed       {t[(False, True)]:>7}  {t[(False, False)]:>5}")
    print(f"  flagged      {t[(True, True)]:>7}  {t[(True, False)]:>5}")
    print(f"wrong answers caught:  {pct(t[(True, False)], t[(True, False)] + t[(False, False)])}")
    print(f"accuracy when passed:  {pct(t[(False, True)], t[(False, True)] + t[(False, False)])}")
    print(f"correct runs flagged:  {pct(t[(True, True)], t[(True, True)] + t[(False, True)])}"
          "   <- false alarms")

    # Routing: rule violations mean the conclusion is wrong; grounding-only issues
    # mean the evidence is sloppy. First cut, thresholds not tuned yet.
    print("\nrouting (reject = any FMEA rule broken, review = evidence errors only):")
    rt = Counter()
    for x in rows:
        rule_broken = any(re.match(r"R\d", s) for s in x["reasons"]) or not x["run"]["diagnosis"]
        route = "reject" if rule_broken else "review" if x["reasons"] else "approve"
        rt[(route, x["correct"])] += 1
    for route in ("approve", "review", "reject"):
        c, w = rt[(route, True)], rt[(route, False)]
        print(f"   {route:8} {c + w:>4} runs   accuracy {pct(c, c + w)}")

    # Consistency across repeated runs.
    by_case = defaultdict(list)
    for x in rows:
        by_case[x["case"].case_id].append(x)
    k = min(len(v) for v in by_case.values())
    if k > 1:
        print(f"\nconsistency ({k} runs per case):")
        buckets = defaultdict(lambda: [0, 0])
        unanimous_wrong, p1, pk = 0, [], []
        for cid, xs in by_case.items():
            ans, share = agreement([x["run"]["diagnosis"] for x in xs])
            maj_correct = exact_match(ans, cases[cid].label) if ans != ("<no answer>",) else False
            b = buckets["unanimous" if share == 1 else "majority" if share > 0.5 else "split"]
            b[0] += maj_correct
            b[1] += 1
            unanimous_wrong += share == 1 and not maj_correct
            c = sum(x["correct"] for x in xs)
            p1.append(c / len(xs))
            pk.append(pass_hat_k(len(xs), c, k))
        for name in ("unanimous", "majority", "split"):
            b = buckets[name]
            print(f"   {name:10} cases: {b[1]:>3}   majority answer correct: {pct(b[0], b[1])}")
        print(f"   unanimous but wrong: {unanimous_wrong}")
        print(f"   pass^1 = {sum(p1) / len(p1):.2f}   pass^{k} = {sum(pk) / len(pk):.2f}")

    # Is the agent's own confidence worth anything?
    print("\nstated confidence vs accuracy:")
    for lo, hi in ((0, 0.7), (0.7, 0.85), (0.85, 1.01)):
        xs = [x for x in ok if lo <= x["run"]["diagnosis"]["confidence"] < hi]
        if xs:
            print(f"   [{lo:.2f}, {min(hi, 1):.2f}):  {pct(sum(x['correct'] for x in xs), len(xs))}")
    print(f"\nsaved {run_dir / 'checks.jsonl'}")


if __name__ == "__main__":
    main()
