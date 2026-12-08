"""FMEA rule check: does the conclusion follow from the evidence?

Grounding asks "are the claims true?". This asks "do true claims justify the
diagnosis?". Evidence is recomputed independently from the database, from the
same data the agent was allowed to see (so hard mode hides errors here too).

Rules:
  R1 consistent_verdict  - components non-empty iff verdict is failure_imminent
  R2 evidence_exists     - each predicted component has its error code in the last
                           48h AND its FMEA sensor shifted the expected way (dev data:
                           both = 100% real failures, error only = 6%, sensor only = 0%).
                           In hard mode (no error log) the sensor shift alone is required.
  R3 evidence_cited      - each predicted component is backed by at least one claim
  R4 no_ignored_evidence - a component with BOTH an error code and a sensor shift
                           was not left out
  R5 action_fits_verdict - e.g. no "replace" on a no_failure verdict
"""

from dataclasses import dataclass, field

import duckdb

from groundtruth.agent.tools import CaseTools
from groundtruth.config import WINDOW_HOURS
from groundtruth.data.cases import Case
from groundtruth.fmea import FMEA, NOTABLE_Z

EVIDENCE_TELEMETRY_HOURS = 24

ALLOWED_ACTIONS = {
    "failure_imminent": {"replace_component", "inspect_component", "escalate_to_engineer"},
    "no_failure": {"continue_monitoring", "inspect_component"},
    "insufficient_evidence": {"escalate_to_engineer", "inspect_component", "continue_monitoring"},
}


@dataclass
class Evidence:
    error_hits: dict[str, list[str]]     # component -> its error codes seen in the window
    sensor_hits: dict[str, float]        # component -> z of its sensor, if shifted the FMEA way
    errors_available: bool

    def supports(self, comp: str) -> bool:
        if not self.errors_available:
            return comp in self.sensor_hits
        return bool(self.error_hits.get(comp)) and comp in self.sensor_hits

    def strong(self) -> set[str]:
        return {c for c in FMEA if self.error_hits.get(c) and c in self.sensor_hits}


@dataclass
class RuleResult:
    violations: list[str] = field(default_factory=list)
    evidence: Evidence | None = None

    @property
    def passed(self) -> bool:
        return not self.violations


def gather_evidence(con: duckdb.DuckDBPyConnection, case: Case, hide_errors: bool) -> Evidence:
    t = CaseTools(con, case.machine_id, case.as_of, hide_errors=hide_errors)
    errs = t.get_errors(max(1, WINDOW_HOURS // 24))
    seen = {e for _, e in errs.get("errors", [])}
    sensors = t.get_telemetry_summary(EVIDENCE_TELEMETRY_HOURS)["sensors"]
    error_hits, sensor_hits = {}, {}
    for comp, f in FMEA.items():
        hits = sorted(seen & set(f["error_codes"]))
        if hits:
            error_hits[comp] = hits
        z = sensors[f["sensor"]]["z_vs_baseline"]
        if z is not None and (z >= NOTABLE_Z if f["direction"] == "up" else z <= -NOTABLE_Z):
            sensor_hits[comp] = z
    return Evidence(error_hits, sensor_hits, "errors" in errs)


def _claim_backs(claim: dict, comp: str) -> bool:
    f = FMEA[comp]
    if claim.get("component") == comp:
        return True
    if claim.get("kind") == "error_count" and claim.get("error_id") in f["error_codes"] \
            and (claim.get("count") or 0) > 0:
        return True
    if claim.get("kind") == "sensor_stat" and claim.get("sensor") == f["sensor"] \
            and claim.get("direction") in (None, f["direction"]):
        return True
    return False


def check_rules(run: dict, con: duckdb.DuckDBPyConnection, case: Case) -> RuleResult:
    d = run.get("diagnosis")
    if not d:
        return RuleResult(["no diagnosis produced"])
    ev = gather_evidence(con, case, run.get("hide_errors", False))
    res = RuleResult(evidence=ev)
    comps, verdict = set(d["components"]), d["verdict"]

    if (verdict == "failure_imminent") != bool(comps):
        res.violations.append(f"R1 verdict {verdict} with components {sorted(comps)}")
    for comp in sorted(comps):
        if not ev.supports(comp):
            f = FMEA[comp]
            has_err = bool(ev.error_hits.get(comp))
            has_sen = comp in ev.sensor_hits
            missing = ([] if has_err or not ev.errors_available else
                       [f"no {f['error_codes']} in last {WINDOW_HOURS}h"]) + \
                      ([] if has_sen else [f"no {f['sensor']} {f['direction']} shift"])
            res.violations.append(f"R2 {comp} predicted without both kinds of evidence: "
                                  + "; ".join(missing))
        if not any(_claim_backs(c, comp) for c in d["claims"]):
            res.violations.append(f"R3 {comp} predicted but no claim supports it")
    for comp in sorted(ev.strong() - comps):
        res.violations.append(f"R4 ignored {comp}: {ev.error_hits[comp]} logged and "
                              f"{FMEA[comp]['sensor']} z={ev.sensor_hits[comp]}")
    if d["recommended_action"] not in ALLOWED_ACTIONS[verdict]:
        res.violations.append(f"R5 action {d['recommended_action']} does not fit verdict {verdict}")
    return res
