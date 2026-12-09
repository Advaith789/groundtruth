"""Trust checks for the hydraulic agent. Deterministic, no LLM.

Grounding (same idea as Azure): every claim cites a real call of the right tool, and
its value, and every number in its statement, matches that call's result. Every tool
call is re-executed to confirm the agent saw authentic data.

Rules (signatures recomputed from the database with dev thresholds):
  R1 verdict/components consistent
  R2 a predicted component lacks its evidence: for cooler and valve the primary
     signature must fire (on dev the primary alone was always right); for pump and
     accumulator at least one signature must fire
  R3 a predicted component is not backed by a claim on one of its signature features
  R4 a reliable component was left out although its evidence is decisive: the primary
     signature fires (cooler, valve) or all its signatures fire (pump)
  R5 the action does not fit the verdict

Review notes (W, not rule breaks): the cycle's own evidence is ambiguous. On dev,
when the two accumulator signatures disagree the primary one is right only 58% of the
time (88% when they agree); for the pump, disagreement is rare and the primary is
usually wrong then. For the valve the primary signature was always right, so valve
disagreement is not flagged. Chosen on dev only.
"""

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field

import duckdb

from groundtruth.hydraulic.data import HydCase
from groundtruth.hydraulic.fmea import SIGNATURES, feature_value, fires, reliable, thresholds
from groundtruth.hydraulic.tools import HydTools
from groundtruth.trust.grounding import (
    ClaimCheck,
    GroundingResult,
    _close,
    _numbers_in,
    _statement_numbers_ok,
    _subset_equal,
)

EXPECTED_TOOL = {"cycle_stat": "get_cycle_summary", "trace_value": "get_cycle_trace"}
AMBIGUITY_REVIEW = ("pump", "accumulator")
PRIMARY_DECISIVE = ("cooler", "valve")    # dev: primary signature right even on disagreement
ALLOWED_ACTIONS = {
    "degradation_found": {"replace_component", "inspect_component", "escalate_to_engineer"},
    "all_healthy": {"continue_monitoring", "inspect_component"},
    "insufficient_evidence": {"escalate_to_engineer", "inspect_component", "continue_monitoring"},
}
_SENSOR_ID = re.compile(r"\b(?:PS|EPS|FS|TS|VS)\d\b|@\d+s\b", re.I)
VOCAB = [60.0, 6.0, 1.0, 10.0]      # "60 s cycle", "first 6 s", "1 Hz", "10%"


def _check_claim(claim: dict, call: dict) -> tuple[list[str], bool]:
    res = call["result"]
    if claim["kind"] == "cycle_stat":
        stat = claim.get("stat")
        if stat is None:
            return ["cycle_stat claim missing stat"], False
        actual = res.get("sensors", {}).get(claim["sensor"], {}).get(stat)
        if actual is None:
            return [f"{claim['sensor']}.{stat} not in cited result"], True
        if not _close(claim["value"], actual):
            return [f"value: claimed {claim['sensor']}.{stat}={claim['value']}, data says {actual}"], True
        return [], True
    sec = claim.get("second")
    if sec is None:
        return ["trace_value claim missing second"], False
    if res.get("sensor") != claim["sensor"]:
        return [f"cited trace is for {res.get('sensor')}, not {claim['sensor']}"], True
    vals = dict((t, v) for t, v in res.get("values", []))
    if sec not in vals:
        return [f"second {sec} not in cited trace"], True
    if not _close(claim["value"], vals[sec]):
        return [f"value: claimed {claim['sensor']}@{sec}s={claim['value']}, data says {vals[sec]}"], True
    return [], True


def check_grounding(run: dict, con: duckdb.DuckDBPyConnection, case: HydCase) -> GroundingResult:
    calls = {c["call_id"]: c for c in run.get("tool_calls", [])}
    claims = (run.get("diagnosis") or {}).get("claims", [])
    cuts = thresholds(con)
    vocab = VOCAB + list(cuts.values()) + [s.dev_auc for s in SIGNATURES]
    checks = []
    for i, claim in enumerate(claims):
        call = calls.get(claim.get("source_call_id"))
        if call is None:
            checks.append(ClaimCheck(i, claim["kind"], "contradicted",
                                     [f"cites {claim.get('source_call_id')!r}, which was never called"]))
            continue
        if call["name"] != EXPECTED_TOOL[claim["kind"]]:
            checks.append(ClaimCheck(i, claim["kind"], "contradicted",
                                     [f"{claim['kind']} claim cites {call['name']}, wrong source"]))
            continue
        fails, verifiable = _check_claim(claim, call)
        allowed = (_numbers_in(call["result"]) + _numbers_in(call["args"]) + vocab
                   + _numbers_in({k: v for k, v in claim.items() if k != "statement"}))
        bad = _statement_numbers_ok(_SENSOR_ID.sub(" ", claim.get("statement", "")), allowed)
        if bad:
            fails.append(f"statement numbers not in data: {bad}")
        status = "contradicted" if fails and verifiable else (
            "unverifiable" if not verifiable else "supported")
        checks.append(ClaimCheck(i, claim["kind"], status, fails))

    authentic = True
    fresh = HydTools(con, case.cycle)
    for c in run.get("tool_calls", []):
        redo = json.loads(json.dumps(fresh.registry()[c["name"]](**c["args"])))
        redo.pop("call_id", None)
        authentic &= _subset_equal(c["result"], redo)

    n = len(checks)
    sup = sum(c.status == "supported" for c in checks)
    reasons = [f"claim {c.index} ({c.kind}): {f}" for c in checks for f in c.failures]
    if n == 0:
        reasons.append("no claims: diagnosis cites no evidence")
    if not authentic:
        reasons.append("tool results shown to the agent differ from the database")
    return GroundingResult(checks, authentic, n, sup,
                           sum(c.status == "contradicted" for c in checks),
                           sup / n if n else 0.0, reasons)


@dataclass
class HydRuleResult:
    violations: list[str] = field(default_factory=list)   # R*: conclusion does not follow
    notes: list[str] = field(default_factory=list)        # W*: evidence ambiguous, review
    firing: dict[str, list[bool]] = field(default_factory=dict)


def signature_state(con, case: HydCase) -> dict[str, list[tuple[str, bool]]]:
    cuts = thresholds(con)
    out: dict[str, list[tuple[str, bool]]] = {}
    for s in SIGNATURES:
        out.setdefault(s.component, []).append(
            (s.feature, fires(s, feature_value(con, case.cycle, s.feature), cuts)))
    return out


def _claim_feature(claim: dict) -> str:
    if claim["kind"] == "trace_value":
        return f"{claim['sensor']}@{claim.get('second')}s"
    return f"{claim['sensor']}.{claim.get('stat')}"


def check_rules(run: dict, con: duckdb.DuckDBPyConnection, case: HydCase) -> HydRuleResult:
    state = signature_state(con, case)
    res = HydRuleResult(firing={c: [f for _, f in v] for c, v in state.items()})
    for comp in AMBIGUITY_REVIEW:
        fs = [f for _, f in state[comp]]
        if any(fs) and not all(fs):
            on = [n for n, f in state[comp] if f]
            res.notes.append(f"W {comp} signatures disagree (firing: {on})")
    d = run.get("diagnosis")
    if not d:
        res.violations.append("no diagnosis produced")
        return res
    comps, verdict = set(d["components"]), d["verdict"]
    if (verdict == "degradation_found") != bool(comps):
        res.violations.append(f"R1 verdict {verdict} with components {sorted(comps)}")
    cited = {_claim_feature(c) for c in d["claims"]}
    for comp in sorted(comps):
        if comp in PRIMARY_DECISIVE and not state[comp][0][1]:
            res.violations.append(f"R2 {comp} predicted but its primary signature "
                                  f"{state[comp][0][0]} does not fire")
        elif not any(f for _, f in state[comp]):
            res.violations.append(f"R2 {comp} predicted but none of its signatures fire "
                                  f"({[n for n, _ in state[comp]]})")
        if not cited & {n for n, _ in state[comp]}:
            res.violations.append(f"R3 {comp} predicted but no claim on its signatures "
                                  f"({[n for n, _ in state[comp]]})")
    for comp, sigs in state.items():
        if comp in comps or not reliable(comp):
            continue
        if comp in PRIMARY_DECISIVE and sigs[0][1]:
            res.violations.append(f"R4 ignored {comp}: its primary signature {sigs[0][0]} fires")
        elif all(f for _, f in sigs):
            res.violations.append(f"R4 ignored {comp}: all its signatures fire "
                                  f"({[n for n, _ in sigs]})")
    if d["recommended_action"] not in ALLOWED_ACTIONS[verdict]:
        res.violations.append(f"R5 action {d['recommended_action']} does not fit verdict {verdict}")
    return res


def make_verifier(con: duckdb.DuckDBPyConnection, case: HydCase) -> Callable[[dict], list[str]]:
    """Repair feedback: grounding errors and rule breaks. W notes are NOT fed back: they
    describe the data, not a mistake, and feeding them back would push the agent toward
    whatever the weak signature says (Goodhart)."""
    def verify(run: dict) -> list[str]:
        return check_grounding(run, con, case).reasons + check_rules(run, con, case).violations
    return verify
