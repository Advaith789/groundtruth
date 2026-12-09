"""Run the agent on hydraulic-rig cycles and save full transcripts.

    python scripts/hyd_run_agent.py --n 3                     # 3 dev cycles, 1 run each
    python scripts/hyd_run_agent.py --n 20 --runs 3 --repair
    python scripts/hyd_run_agent.py --split test --n 30 --runs 3 --repair --final

Cases are sampled one per condition combination (cycles within a combination are
near-copies). Every request goes through the zero-spend TokenLedger. The test split
runs once (runs/FINAL_HYD_TEST_RUN blocks a second attempt).
"""

import argparse
import json
import random
from dataclasses import asdict
from datetime import datetime, timezone

from dotenv import dotenv_values
from openai import OpenAI

from groundtruth.agent.loop import DEFAULT_MODEL, run_agent
from groundtruth.config import ROOT, RUNS_DIR
from groundtruth.eval.metrics import exact_match
from groundtruth.hydraulic.agent import make_domain
from groundtruth.hydraulic.data import HydCase, connect, load_cases
from groundtruth.hydraulic.tools import HydTools
from groundtruth.hydraulic.trust import make_verifier
from groundtruth.llm.budget import TokenLedger


def pick_cases(con, cases: list[HydCase], n: int, seed: int) -> list[HydCase]:
    combo = dict(con.execute("SELECT cycle, [cooler, valve, pump, accumulator]::VARCHAR "
                             "FROM profile").fetchall())
    groups: dict[str, list[HydCase]] = {}
    for c in cases:
        groups.setdefault(combo[c.cycle], []).append(c)
    rng = random.Random(seed)
    keys = rng.sample(sorted(groups), min(n, len(groups)))
    return [rng.choice(groups[k]) for k in keys]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--repair", action="store_true")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    marker = RUNS_DIR / "FINAL_HYD_TEST_RUN"
    if args.split == "test":
        if not args.final:
            raise SystemExit("--split test is the held-out evaluation; pass --final to confirm")
        if marker.exists():
            raise SystemExit(f"held-out hydraulic test run already done: {marker.read_text().strip()}")

    key = dotenv_values(ROOT / ".env").get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("OPENAI_API_KEY missing from .env")
    client = OpenAI(api_key=key, max_retries=1)
    ledger = TokenLedger()
    print(f"tokens used today (UTC) before this run: {ledger.used_today():,} / {ledger.daily_cap:,}")

    con = connect()
    domain = make_domain(con)
    cases = pick_cases(con, load_cases(con, args.split), args.n, args.seed)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RUNS_DIR / f"hyd-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        marker.write_text(f"{stamp} {vars(args)}\n")

    with open(out_dir / "runs.jsonl", "w") as f:
        for case in cases:
            for r in range(args.runs):
                tools = HydTools(con, case.cycle)
                verifier = make_verifier(con, case) if args.repair else None
                run = run_agent(client, ledger, tools, case, args.model,
                                verifier=verifier, domain=domain)
                record = {"run_index": r, "label": list(case.label), "kind": case.kind, **asdict(run)}
                f.write(json.dumps(record, default=str) + "\n")
                pred = tuple(run.diagnosis["components"]) if run.diagnosis else None
                ok = exact_match(pred, case.label) if pred is not None else None
                print(f"{case.case_id} run{r} [{run.status}] label={list(case.label)} "
                      f"pred={list(pred) if pred is not None else None} correct={ok}"
                      + (f" (was {run.initial_diagnosis['components']}, repaired)"
                         if run.initial_diagnosis else "")
                      + f" steps={run.steps} tokens={run.input_tokens}+{run.output_tokens} "
                      f"{run.latency_s}s" + (f" err={run.error}" if run.error else ""), flush=True)
                if run.status == "budget":
                    print("Budget guard stopped the run.")
                    print(f"saved to {out_dir}")
                    return

    print(f"\ntokens used today (UTC) after: {ledger.used_today():,} / {ledger.daily_cap:,}")
    print(f"saved to {out_dir}")


if __name__ == "__main__":
    main()
