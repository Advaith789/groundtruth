"""Hydraulic port: leak-free split, hidden cycle index, trust checks on hand-made slop,
and the shared loop driven by a fake client. No API calls."""

import copy
import json
from dataclasses import asdict

import pytest

from groundtruth.hydraulic.agent import make_domain
from groundtruth.hydraulic.data import HYD_DB, connect, load_cases
from groundtruth.hydraulic.fmea import SIGNATURES, thresholds
from groundtruth.hydraulic.schemas import HydStep
from groundtruth.hydraulic.tools import HydTools
from groundtruth.hydraulic.trust import check_grounding, check_rules, signature_state
from groundtruth.llm.budget import TokenLedger
from groundtruth.agent.loop import run_agent
from tests.test_loop import FakeClient


@pytest.fixture(scope="module")
def hcon():
    if not HYD_DB.exists():
        pytest.skip("hydraulic db not built; run scripts/hyd_build_db.py")
    c = connect()
    yield c
    c.close()


@pytest.fixture(scope="module")
def hcases(hcon):
    return load_cases(hcon)


def test_split_by_condition_combination(hcon):
    """No cooler/valve/pump/accumulator combination appears on both sides."""
    both = hcon.execute("""
        SELECT count(*) FROM (
          SELECT p.cooler, p.valve, p.pump, p.accumulator, count(DISTINCT c.split) n
          FROM cases c JOIN profile p USING (cycle) GROUP BY ALL) WHERE n > 1""").fetchone()[0]
    assert both == 0


def test_thresholds_ignore_test_split(hcon):
    """Thresholds are fit on dev only: deleting every test cycle changes nothing."""
    import duckdb
    from groundtruth.hydraulic import fmea
    mem = duckdb.connect()
    mem.execute(f"ATTACH '{HYD_DB}' AS h (READ_ONLY)")
    mem.execute("CREATE TABLE cases AS SELECT * FROM h.cases WHERE split = 'dev'")
    for t in ("features", "trace"):
        mem.execute(f"CREATE TABLE {t} AS SELECT * FROM h.{t} "
                    "WHERE cycle IN (SELECT cycle FROM cases)")
    assert fmea._thresholds(mem) == thresholds(hcon)


def test_agent_never_sees_cycle_number(hcon, hcases):
    case = next(c for c in hcases if c.cycle > 1000)
    t = HydTools(hcon, case.cycle)
    t.get_rig_info(), t.get_cycle_summary(), t.get_cycle_trace("PS2", 0, 59)
    text = json.dumps([c.result for c in t.calls]) + make_domain(hcon).alert(case, False)
    assert case.case_id not in text and f'"cycle": {case.cycle}' not in text
    assert str(case.cycle) not in make_domain(hcon).alert(case, False)


@pytest.fixture(scope="module")
def good(hcon, hcases):
    """A faithful run on a dev cycle: predict exactly the components whose signatures
    all fire, and cite every signature value."""
    case = next(c for c in hcases if c.split == "dev" and len(c.label) == 2)
    t = HydTools(hcon, case.cycle)
    summ = t.get_cycle_summary()
    traces = {s: t.get_cycle_trace(s, 0, 59) for s in {"PS1", "PS2", "PS3"}}
    claims = []
    for sig in SIGNATURES:
        if "@" in sig.feature:
            s, sec = sig.feature.split("@")
            sec = int(sec.rstrip("s"))
            v = dict(map(tuple, traces[s]["values"]))[sec]
            claims.append({"kind": "trace_value", "source_call_id": traces[s]["call_id"],
                           "statement": f"{s} at second {sec} is {v}", "sensor": s,
                           "stat": None, "second": sec, "value": v})
        else:
            s, st = sig.feature.split(".")
            v = summ["sensors"][s][st]
            claims.append({"kind": "cycle_stat", "source_call_id": summ["call_id"],
                           "statement": f"{s} {st} is {v}", "sensor": s, "stat": st,
                           "second": None, "value": v})
    state = signature_state(hcon, case)
    comps = [c for c, sigs in state.items() if all(f for _, f in sigs)]
    d = {"verdict": "degradation_found" if comps else "all_healthy", "components": comps,
         "claims": claims, "recommended_action": "inspect_component", "confidence": 0.7,
         "rationale": "x"}
    run = {"case_id": case.case_id, "diagnosis": d, "tool_calls": [asdict(c) for c in t.calls]}
    return case, json.loads(json.dumps(run))


def test_faithful_run_passes(hcon, good):
    case, run = good
    g = check_grounding(run, hcon, case)
    assert g.n_supported == g.n_claims == len(SIGNATURES) and g.tool_results_authentic, g.reasons
    assert check_rules(run, hcon, case).violations == []


def _mut(run, fn):
    r = copy.deepcopy(run)
    fn(r["diagnosis"])
    return r


@pytest.mark.parametrize("slop, expected", [
    (lambda d: d["claims"][0].update(value=d["claims"][0]["value"] + 3), "value:"),
    (lambda d: d["claims"][0].update(statement="TS4 mean is 99.9"), "statement numbers"),
    (lambda d: d["claims"][0].update(source_call_id="call_42"), "never called"),
    (lambda d: d["claims"][4].update(second=59, value=d["claims"][4]["value"]), "value:"),
    (lambda d: d["claims"][0].update(stat="max"), "value:"),
])
def test_grounding_catches_slop(hcon, good, slop, expected):
    case, run = good
    reasons = check_grounding(_mut(run, slop), hcon, case).reasons
    assert any(expected in r for r in reasons), reasons


def test_rules_catch_unsupported_and_ignored(hcon, good):
    case, run = good
    state = signature_state(hcon, case)
    silent = next((c for c, s in state.items() if not any(f for _, f in s)), None)
    if silent:   # predicting a component with no firing signature -> R2
        bad = _mut(run, lambda d: d.update(verdict="degradation_found",
                                           components=d["components"] + [silent]))
        assert any(v.startswith("R2") for v in check_rules(bad, hcon, case).violations)
    firing = [c for c in run["diagnosis"]["components"] if c != "accumulator"]
    if firing:   # dropping a reliable component whose signatures all fire -> R4
        drop = _mut(run, lambda d: d["components"].remove(firing[0]))
        assert any(v.startswith("R4") for v in check_rules(drop, hcon, case).violations)
    bad = _mut(run, lambda d: d.update(recommended_action="replace_component", verdict="all_healthy",
                                       components=[]))
    assert any(v.startswith("R5") for v in check_rules(bad, hcon, case).violations)


def test_shared_loop_runs_hydraulic_domain(hcon, good, tmp_path):
    case, run = good
    call = HydStep.model_validate({"action": "call_tools", "diagnosis": None, "tool_requests": [
        {"tool": "get_cycle_summary", "sensor": None, "start_second": None, "end_second": None},
        {"tool": "get_cycle_trace", "sensor": "PS2", "start_second": 5, "end_second": 12}]})
    final = HydStep.model_validate({"action": "final", "tool_requests": [],
                                    "diagnosis": run["diagnosis"]})
    client = FakeClient([call, final])
    out = run_agent(client, TokenLedger(tmp_path / "l.sqlite"), HydTools(hcon, case.cycle), case,
                    domain=make_domain(hcon))
    assert out.status == "ok" and [c["name"] for c in out.tool_calls] == [
        "get_cycle_summary", "get_cycle_trace"]
    assert out.tool_calls[1]["args"] == {"sensor": "PS2", "start_second": 5, "end_second": 12}
    assert "hydraulic test rig" in client.requests[0]["messages"][0]["content"]
