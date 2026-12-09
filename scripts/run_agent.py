"""Run the agent on a few dev cases and save full transcripts.

    python scripts/run_agent.py --n 3                # 3 dev cases, 1 run each
    python scripts/run_agent.py --n 20 --runs 5      # consistency data
    python scripts/run_agent.py --n 3 --hide-errors  # hard mode
    python scripts/run_agent.py --n 20 --runs 5 --repair   # verify-and-repair

Every request goes through the zero-spend TokenLedger. Dev split by default.

    python scripts/run_agent.py --split test --n 30 --runs 3 --repair --final

The test split is the held-out final evaluation: it needs --final and runs only
once (a marker file in runs/ blocks a second attempt, so nobody tunes on it).
"""

import argparse
import json
import random
from dataclasses import asdict
from datetime import datetime, timezone

from dotenv import dotenv_values
from openai import OpenAI

from groundtruth.agent.loop import DEFAULT_MODEL, run_agent
from groundtruth.agent.tools import CaseTools
from groundtruth.config import ROOT, RUNS_DIR
from groundtruth.data.cases import load_cases
from groundtruth.data.load import connect
from groundtruth.eval.metrics import exact_match
from groundtruth.llm.budget import TokenLedger
from groundtruth.trust.verify import make_verifier


def pick_cases(cases, n: int, seed: int):
    """Deterministic sample, about 2/3 failures and 1/3 normal windows."""
    rng = random.Random(seed)
    fails = [c for c in cases if c.kind == "failure"]
    normals = [c for c in cases if c.kind == "normal"]
    n_normal = n // 3
    return rng.sample(fails, n - n_normal) + rng.sample(normals, n_normal)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--hide-errors", action="store_true")
    ap.add_argument("--repair", action="store_true",
                    help="verify each final answer and send failures back once for revision")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true",
                    help="required with --split test: confirms this is the one held-out run")
    args = ap.parse_args()

    marker = RUNS_DIR / "FINAL_TEST_RUN"
    if args.split == "test":
        if not args.final:
            raise SystemExit("--split test is the held-out evaluation; pass --final to confirm")
        if marker.exists():
            raise SystemExit(f"held-out test run already done: {marker.read_text().strip()}")

    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY missing from .env")
    client = OpenAI(api_key=key, max_retries=1)
    ledger = TokenLedger()
    print(f"tokens used today (UTC) before this run: {ledger.used_today():,} / {ledger.daily_cap:,}")

    con = connect()
    cases = pick_cases(load_cases(con, args.split), args.n, args.seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        marker.write_text(f"{stamp} {vars(args)}\n")

    with open(out_dir / "runs.jsonl", "w") as f:
        for case in cases:
            for r in range(args.runs):
                tools = CaseTools(con, case.machine_id, case.as_of, hide_errors=args.hide_errors)
                verifier = make_verifier(con, case) if args.repair else None
                run = run_agent(client, ledger, tools, case, args.model, verifier=verifier)
                record = {"run_index": r, "label": list(case.label), "kind": case.kind, **asdict(run)}
                f.write(json.dumps(record, default=str) + "\n")
                pred = tuple(run.diagnosis["components"]) if run.diagnosis else None
                ok = exact_match(pred, case.label) if pred is not None else None
                print(f"{case.case_id} run{r} [{run.status}] label={list(case.label)} "
                      f"pred={list(pred) if pred is not None else None} correct={ok} "
                      + (f" (was {run.initial_diagnosis['components']}, repaired)"
                         if run.initial_diagnosis else "")
                      + f" steps={run.steps} tokens={run.input_tokens}+{run.output_tokens} "
                      f"{run.latency_s}s" + (f" err={run.error}" if run.error else ""))
                if run.status == "budget":
                    print("Budget guard stopped the run.")
                    print(f"saved to {out_dir}")
                    return

    print(f"\ntokens used today (UTC) after: {ledger.used_today():,} / {ledger.daily_cap:,}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
