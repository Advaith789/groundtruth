"""The agent's tools must never return data at or after the alert time.

This matters most for maintenance: nearly every failure has a replacement row
logged at the exact failure timestamp, which would hand the agent the answer.
"""

from datetime import datetime

import pytest

from groundtruth.agent.tools import CaseTools


def _ts(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d %H:00")


def test_maintenance_leak_exists_in_raw_data(con):
    """Guards the premise: if this ever fails, the dataset changed."""
    matched = con.execute("""
        SELECT count(*) FROM failures f JOIN maint m
        ON m.machineID = f.machineID AND m.datetime = f.datetime AND m.comp = f.failure
    """).fetchone()[0]
    assert matched > 700


def test_no_tool_returns_data_at_or_after_as_of(con, cases):
    for case in cases:
        t = CaseTools(con, case.machine_id, case.as_of)
        for ts, _ in t.get_maintenance_history(90)["replacements"]:
            assert _ts(ts) < case.as_of, case.case_id
        for ts, _ in t.get_errors(90)["errors"]:
            assert _ts(ts) < case.as_of, case.case_id
        for sensor in ("volt", "vibration"):
            for ts, _ in t.get_telemetry_hourly(sensor, 48)["values"]:
                assert _ts(ts) < case.as_of, case.case_id


def test_failure_time_replacement_is_hidden(con, cases):
    """The replacement logged at the failure moment must not be visible."""
    for case in (c for c in cases if c.kind == "failure"):
        reps = CaseTools(con, case.machine_id, case.as_of).get_maintenance_history(90)
        assert all(_ts(ts) != case.as_of for ts, _ in reps["replacements"])


def test_hide_errors_mode(con, cases):
    case = next(c for c in cases if c.kind == "failure")
    out = CaseTools(con, case.machine_id, case.as_of, hide_errors=True).get_errors(2)
    assert "errors" not in out and "error" in out


@pytest.mark.parametrize("hours", [0, -5, 10_000])
def test_window_args_are_clamped(con, cases, hours):
    case = cases[0]
    out = CaseTools(con, case.machine_id, case.as_of).get_telemetry_summary(hours)
    assert 1 <= out["window_hours"] <= 168
