"""Grounding check: is every claim backed by the data it cites?

Fully deterministic, no LLM. For each claim:
  provenance  - the cited call exists and is the right kind of tool
  value       - the number matches the tool result
  window      - window_hours / days match the cited call's arguments
  direction   - up/down/flat matches z_vs_baseline (sensor claims)
  statement   - every number written in the free-text statement is backed by
                the claim's fields or the cited result (catches "3 occurrences"
                written next to count=2 when the data shows 1)
Per run, every tool call is also re-executed against the database to confirm
the agent was shown authentic data (matters for corrupted-input tests).
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime

import duckdb

from groundtruth.agent.tools import CaseTools
from groundtruth.data.cases import Case
from groundtruth.fmea import RECENT_ERROR_HOURS, direction_of

ABS_TOL = 0.011
REL_TOL = 0.001

EXPECTED_TOOL = {
    "sensor_stat": {"get_telemetry_summary", "get_telemetry_hourly"},
    "error_count": {"get_errors"},
    "last_replacement": {"get_maintenance_history"},
}


@dataclass
class ClaimCheck:
    index: int
    kind: str
    status: str                       # "supported" | "contradicted" | "unverifiable"
    failures: list[str] = field(default_factory=list)


@dataclass
class GroundingResult:
    claims: list[ClaimCheck]
    tool_results_authentic: bool
    n_claims: int
    n_supported: int
    n_contradicted: int
    grounding_rate: float             # supported / claims (0 if no claims)
    reasons: list[str]


def _subset_equal(stored, fresh) -> bool:
    """Every field in `stored` equals the same field in `fresh` (extra fields allowed)."""
    if isinstance(stored, dict):
        return isinstance(fresh, dict) and all(
            k in fresh and _subset_equal(v, fresh[k]) for k, v in stored.items())
    return stored == fresh


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(ABS_TOL, REL_TOL * abs(b))


def _numbers_in(obj) -> list[float]:
    """All numbers anywhere inside a tool result / claim, for statement checks."""
    out: list[float] = []
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out += _numbers_in(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out += _numbers_in(v)
    return out


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2})?")
# Identifiers, not data: comp1, "component 1", error4, "error 4", call_3, machine 12, m012
_ID = re.compile(r"\b(?:comp(?:onent)?|error|call|machine|m)[ _]?\d+\b", re.I)
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
# Numbers that are vocabulary, not data: "30-day baseline", "48 hours" windows are
# allowed when they match a window arg (checked separately below).
_ALWAYS_OK = {30.0}


def _statement_numbers_ok(statement: str, allowed: list[float]) -> list[str]:
    text = _ID.sub(" ", _DATE.sub(" ", statement or ""))
    bad = []
    for tok in _NUM.findall(text):
        x = float(tok)
        candidates = allowed + [abs(a) for a in allowed]
        if x in _ALWAYS_OK or any(_close(x, a) for a in candidates):
            continue
        # percentages / z written with fewer decimals than the data
        if any(abs(x - a) < 0.051 and len(tok.split(".")[-1]) <= 1 for a in candidates):
            continue
        bad.append(tok)
    return bad


def _check_sensor(claim: dict, call: dict) -> tuple[list[str], bool]:
    """Returns (failures, verifiable)."""
    sensor, stat, value = claim.get("sensor"), claim.get("stat"), claim.get("value")
    if sensor is None or stat is None or value is None:
        return ["sensor_stat claim missing sensor/stat/value"], False
    fails = []
    if call["name"] == "get_telemetry_summary":
        s = call["result"].get("sensors", {}).get(sensor)
        if s is None:
            return [f"cited call has no sensor {sensor}"], True
        actual = s.get(stat)
        if actual is None:
            fails.append(f"{sensor}.{stat} not present in cited result")
        elif not _close(value, actual):
            fails.append(f"value: claimed {sensor}.{stat}={value}, data says {actual}")
        if claim.get("window_hours") is not None and claim["window_hours"] != call["args"]["hours"]:
            fails.append(f"window: claimed {claim['window_hours']}h, cited call used "
                         f"{call['args']['hours']}h")
        if claim.get("direction") is not None:
            actual_dir = direction_of(s.get("z_vs_baseline"))
            if actual_dir and claim["direction"] != actual_dir:
                fails.append(f"direction: claimed {sensor} {claim['direction']}, "
                             f"z={s.get('z_vs_baseline')} means {actual_dir}")
    else:  # hourly values: only mean / min / max are checkable
        if call["result"].get("sensor") != sensor:
            return [f"cited hourly call is for {call['result'].get('sensor')}, not {sensor}"], True
        vals = [v for _, v in call["result"].get("values", [])]
        calc = {"mean": sum(vals) / len(vals) if vals else None,
                "min": min(vals, default=None), "max": max(vals, default=None)}.get(stat)
        if calc is None:
            return [f"{stat} not checkable from hourly values"], False
        if abs(value - calc) > max(0.06, REL_TOL * abs(calc)):
            fails.append(f"value: claimed {sensor}.{stat}={value}, hourly data gives {calc:.2f}")
    return fails, True


def _hours_before(ts: str, as_of: datetime) -> float:
    return (as_of - datetime.strptime(ts, "%Y-%m-%d %H:00")).total_seconds() / 3600


def _check_errors(claim: dict, call: dict, as_of: datetime) -> tuple[list[str], bool]:
    # error_id=None means "all codes combined" (e.g. "no errors in the last 48h" -> count=0).
    err, count = claim.get("error_id"), claim.get("count")
    if count is None:
        return ["error_count claim missing count"], False
    if "errors" not in call["result"]:
        return ["cited error log was unavailable"], True
    days = claim.get("days")
    call_days = call["args"]["days"]

    def hit(e: str) -> bool:
        return err is None or e == err

    # Two valid windows: the whole cited call, or its last-48h sub-window.
    windows = {call_days: sum(hit(e) for _, e in call["result"]["errors"])}
    if call_days * 24 >= RECENT_ERROR_HOURS:
        windows[RECENT_ERROR_HOURS // 24] = sum(
            hit(e) for t, e in call["result"]["errors"]
            if _hours_before(t, as_of) <= RECENT_ERROR_HOURS)
    if days is not None and days not in windows:
        return [f"window: claimed {days}d, cited call covers {call_days}d"
                f" (or its last {RECENT_ERROR_HOURS}h)"], True
    actual = windows[days if days is not None else call_days]
    if count != actual:
        return [f"count: claimed {err or 'all codes'} x{count} in {days or call_days}d, "
                f"cited result has x{actual}"], True
    return [], True


def _check_replacement(claim: dict, call: dict) -> tuple[list[str], bool]:
    comp, date = claim.get("component"), claim.get("date")
    if comp is None or date is None:
        return ["last_replacement claim missing component/date"], False
    dates = [t[:10] for t, c in call["result"].get("replacements", []) if c == comp]
    if not dates:
        return [f"no {comp} replacement in cited result"], True
    if max(dates) != date:
        return [f"date: claimed last {comp} replacement {date}, data says {max(dates)}"], True
    return [], True


def check_grounding(run: dict, con: duckdb.DuckDBPyConnection, case: Case) -> GroundingResult:
    calls = {c["call_id"]: c for c in run.get("tool_calls", [])}
    claims = (run.get("diagnosis") or {}).get("claims", [])
    checks: list[ClaimCheck] = []

    for i, claim in enumerate(claims):
        kind = claim.get("kind")
        call = calls.get(claim.get("source_call_id"))
        if call is None:
            checks.append(ClaimCheck(i, kind, "contradicted",
                                     [f"cites {claim.get('source_call_id')!r}, which was never called"]))
            continue
        if call["name"] not in EXPECTED_TOOL.get(kind, set()):
            checks.append(ClaimCheck(i, kind, "contradicted",
                                     [f"{kind} claim cites {call['name']}, wrong source"]))
            continue
        if kind == "error_count":
            fails, verifiable = _check_errors(claim, call, case.as_of)
        else:
            fn = {"sensor_stat": _check_sensor, "last_replacement": _check_replacement}[kind]
            fails, verifiable = fn(claim, call)

        allowed = _numbers_in(call["result"]) + _numbers_in(call["args"]) + _numbers_in(
            {k: v for k, v in claim.items() if k != "statement"})
        # The same window written in other units: "2 days" == "48 hours".
        for k in ("days", "hours"):
            for src in (call["args"], claim):
                v = src.get(k) if k in src else src.get("window_hours" if k == "hours" else "")
                if isinstance(v, (int, float)):
                    allowed += [v * 24, v / 24] if k == "days" else [v / 24, v * 24]
        allowed.append(float(RECENT_ERROR_HOURS))  # the by_code count_last_48h window
        bad = _statement_numbers_ok(claim.get("statement", ""), allowed)
        if bad:
            fails.append(f"statement numbers not in data: {bad}")

        status = "contradicted" if fails and verifiable else (
            "unverifiable" if not verifiable else "supported")
        checks.append(ClaimCheck(i, kind, status, fails))

    # Re-execute every tool call against the DB and compare. Only fields present in
    # the stored result are compared, so runs saved by an older tool version (with
    # fewer fields) can still be checked.
    authentic = True
    fresh = CaseTools(con, case.machine_id, case.as_of, hide_errors=run.get("hide_errors", False))
    for c in run.get("tool_calls", []):
        redo = json.loads(json.dumps(fresh.registry()[c["name"]](**c["args"])))
        redo.pop("call_id", None)
        if not _subset_equal(c["result"], redo):
            authentic = False

    n = len(checks)
    sup = sum(c.status == "supported" for c in checks)
    con_ = sum(c.status == "contradicted" for c in checks)
    reasons = [f"claim {c.index} ({c.kind}): {f}" for c in checks for f in c.failures]
    if n == 0:
        reasons.append("no claims: diagnosis cites no evidence")
    if not authentic:
        reasons.append("tool results shown to the agent differ from the database")
    return GroundingResult(checks, authentic, n, sup, con_, sup / n if n else 0.0, reasons)
