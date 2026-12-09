"""Grounding and rule checks, tested with hand-made slop. No API calls.

We build a faithful run from real tool output, confirm it passes, then inject
one kind of slop at a time and confirm the right check catches it.
"""

import copy
import json
from dataclasses import asdict

import pytest

from groundtruth.agent.tools import CaseTools
from groundtruth.fmea import FMEA
from groundtruth.trust.grounding import check_grounding, direction_of
from groundtruth.trust.rules import check_rules, gather_evidence


@pytest.fixture(scope="module")
def strong_case(con, cases):
    """A dev single-component failure with both an error code and a sensor shift."""
    for c in cases:
        if c.split == "dev" and c.kind == "failure" and len(c.label) == 1:
            ev = gather_evidence(con, c, hide_errors=False)
            if c.label[0] in ev.strong():
                return c
    pytest.skip("no strong case found")


@pytest.fixture
def good_run(con, strong_case):
    comp = strong_case.label[0]
    f = FMEA[comp]
    t = CaseTools(con, strong_case.machine_id, strong_case.as_of)
    summ = t.get_telemetry_summary(24)
    errs = t.get_errors(2)
    s = summ["sensors"][f["sensor"]]
    code = f["error_codes"][0]
    n = sum(e == code for _, e in errs["errors"])
    diagnosis = {
        "verdict": "failure_imminent", "components": [comp],
        "recommended_action": "replace_component", "confidence": 0.8, "rationale": "x",
        "claims": [
            {"kind": "sensor_stat", "source_call_id": summ["call_id"],
             "statement": f"{f['sensor']} mean is {s['mean']} (z={s['z_vs_baseline']})",
             "sensor": f["sensor"], "stat": "mean", "window_hours": 24, "value": s["mean"],
             "direction": direction_of(s["z_vs_baseline"]),
             "error_id": None, "days": None, "count": None, "component": comp, "date": None},
            {"kind": "error_count", "source_call_id": errs["call_id"],
             "statement": f"{code} logged {n} times in 2 days",
             "sensor": None, "stat": None, "window_hours": None, "value": None, "direction": None,
             "error_id": code, "days": 2, "count": n, "component": comp, "date": None},
        ],
    }
    run = {"case_id": strong_case.case_id, "hide_errors": False, "diagnosis": diagnosis,
           "tool_calls": [asdict(c) for c in t.calls]}
    return json.loads(json.dumps(run))  # same shape as a saved run


def _mutate(run, fn):
    r = copy.deepcopy(run)
    fn(r["diagnosis"])
    return r


def test_faithful_run_passes(con, strong_case, good_run):
    g = check_grounding(good_run, con, strong_case)
    assert g.n_supported == g.n_claims == 2 and g.tool_results_authentic, g.reasons
    assert check_rules(good_run, con, strong_case).passed


@pytest.mark.parametrize("slop, expected", [
    (lambda d: d["claims"][0].update(value=d["claims"][0]["value"] + 5), "value:"),
    (lambda d: d["claims"][0].update(
        direction="down" if d["claims"][0]["direction"] == "up" else "up"), "direction:"),
    (lambda d: d["claims"][0].update(window_hours=48), "window:"),
    (lambda d: d["claims"][1].update(count=d["claims"][1]["count"] + 2), "count:"),
    (lambda d: d["claims"][1].update(source_call_id="call_99"), "never called"),
    (lambda d: d["claims"][1].update(statement="logged 7 times"), "statement numbers"),
    (lambda d: d["claims"][0].update(source_call_id=d["claims"][1]["source_call_id"]), "wrong source"),
])
def test_grounding_catches_slop(con, strong_case, good_run, slop, expected):
    g = check_grounding(_mutate(good_run, slop), con, strong_case)
    assert g.n_contradicted >= 1
    assert any(expected in r for r in g.reasons), g.reasons


def test_identifier_numbers_are_not_data(con, strong_case, good_run):
    def f(d):
        d["claims"][1]["statement"] += " This points to component 1, error 4 and machine 12."
    assert check_grounding(_mutate(good_run, f), con, strong_case).n_contradicted == 0


def test_window_in_other_units_is_not_flagged(con, strong_case, good_run):
    def f(d):
        d["claims"][1]["statement"] = d["claims"][1]["statement"].replace("2 days", "48 hours")
    g = check_grounding(_mutate(good_run, f), con, strong_case)
    assert g.n_contradicted == 0, g.reasons


def test_tampered_tool_result_detected(con, strong_case, good_run):
    run = copy.deepcopy(good_run)
    run["tool_calls"][0]["result"]["sensors"]["volt"]["mean"] += 1
    assert not check_grounding(run, con, strong_case).tool_results_authentic


def _other_comp(con, case):
    ev = gather_evidence(con, case, hide_errors=False)
    return next((c for c in FMEA if c not in case.label and not ev.supports(c)), None)


def test_rules_catch_unsupported_component(con, strong_case, good_run):
    other = _other_comp(con, strong_case)
    if other is None:
        pytest.skip("every component has some evidence in this case")
    r = check_rules(_mutate(good_run, lambda d: d["components"].append(other)), con, strong_case)
    assert any(v.startswith("R2") for v in r.violations)
    assert any(v.startswith("R3") for v in r.violations)


def test_rules_catch_ignored_evidence(con, strong_case, good_run):
    def drop(d):
        d.update(verdict="no_failure", components=[], recommended_action="continue_monitoring")
    r = check_rules(_mutate(good_run, drop), con, strong_case)
    assert any(v.startswith("R4") for v in r.violations)


@pytest.mark.parametrize("verdict, comps, action, rule", [
    ("no_failure", ["comp1"], "continue_monitoring", "R1"),
    ("failure_imminent", None, "continue_monitoring", "R5"),
])
def test_rules_catch_inconsistency(con, strong_case, good_run, verdict, comps, action, rule):
    def f(d):
        d.update(verdict=verdict, recommended_action=action)
        if comps is not None:
            d["components"] = comps
    r = check_rules(_mutate(good_run, f), con, strong_case)
    assert any(v.startswith(rule) for v in r.violations), r.violations


def test_all_codes_error_count(con, strong_case, good_run):
    """error_id=None counts every code: a correct total passes, a false 'no errors' fails."""
    errs = next(c for c in good_run["tool_calls"] if c["name"] == "get_errors")
    total = len(errs["result"]["errors"])
    base = {"kind": "error_count", "source_call_id": errs["call_id"], "sensor": None,
            "stat": None, "window_hours": None, "value": None, "direction": None,
            "error_id": None, "days": 2, "component": None, "date": None}
    ok = _mutate(good_run, lambda d: d["claims"].append(
        dict(base, statement=f"{total} errors in the last 2 days", count=total)))
    g = check_grounding(ok, con, strong_case)
    assert g.n_supported == g.n_claims, g.reasons
    assert total > 0  # strong case has a recent error, so "no errors" is slop
    bad = _mutate(good_run, lambda d: d["claims"].append(
        dict(base, statement="no errors in the last 2 days", count=0)))
    assert any("all codes" in r for r in check_grounding(bad, con, strong_case).reasons)
