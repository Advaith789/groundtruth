"""The hydraulic use case plugged into the shared agent loop."""

import duckdb

from groundtruth.agent.loop import Domain
from groundtruth.hydraulic.fmea import as_manual, thresholds
from groundtruth.hydraulic.schemas import HydStep, HydToolRequest
from groundtruth.hydraulic.tools import HydTools

PROMPT = """You are a condition-monitoring agent for a hydraulic test rig.
A 60-second load cycle just finished. Decide which of its four components (cooler,
valve, pump, accumulator) are degraded, using only this cycle's sensor data.

Tools (request several at once if useful):
- get_rig_info(): sensors, units and sampling rates.
- get_cycle_summary(): per sensor, whole-cycle mean, std, min, max, start_mean (first 6 s)
  and end_mean (last 6 s).
- get_cycle_trace(sensor, start_second, end_second): the sensor's 1 Hz values in that range.
  Use it for signatures written SENSOR@Ns (the value at second N). Request only the seconds
  you need (e.g. start_second 8, end_second 9), not the whole cycle.

{manual}

Rules:
- Check every component's signatures against this cycle's values before deciding. For each
  signature, write the value, the limit and whether it fires ("SE.mean 55.2 <= 57.954: fires").
- Every claim must cite the call_id of the tool result it comes from, and copy the value
  exactly. cycle_stat claims name sensor and stat; trace_value claims name sensor and second.
- Back each degraded component with a claim on one of its signature features, and also
  cite the signatures that show the other components are healthy.
- For a WEAK component, if its signatures disagree, say so in the rationale and lower your
  confidence; do not present a hint as certain.
- components must be empty unless verdict is degradation_found.

Reply with one JSON object per turn: action "call_tools" with tool_requests, or
action "final" with the diagnosis."""


def _alert(case, hide_errors: bool) -> str:
    # No cycle number or case id: the cycle index leaks the condition schedule.
    return "ALERT: a load cycle on the hydraulic rig needs a condition assessment. Diagnose it."


def _run_tool(tools: HydTools, req: HydToolRequest) -> dict:
    if req.tool == "get_cycle_trace":
        return tools.get_cycle_trace(req.sensor or "", req.start_second or 0,
                                     59 if req.end_second is None else req.end_second)
    return tools.registry()[req.tool]()


def make_domain(con: duckdb.DuckDBPyConnection) -> Domain:
    return Domain("hydraulic", PROMPT.format(manual=as_manual(thresholds(con))),
                  HydStep, _alert, _run_tool)
