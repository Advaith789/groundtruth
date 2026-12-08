"""The agent: a hand-written loop over OpenAI chat completions.

We do not use OpenAI's `tools` parameter. OpenAI's free-token terms exclude
"tool use", and plain structured output is unambiguously covered. Each turn the
model returns one AgentStep (JSON, schema-enforced): either tool requests,
which our code runs, or the final Diagnosis.

Every request passes the TokenLedger first, so a run can never go over the
free-tier cap or use a non-free model.
"""

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, Field

from groundtruth.agent.schemas import Diagnosis, Sensor
from groundtruth.agent.tools import CaseTools
from groundtruth.data.cases import Case
from groundtruth.fmea import NOTABLE_Z, as_manual
from groundtruth.llm.budget import BudgetExceeded, TokenLedger

DEFAULT_MODEL = "gpt-4o-mini-2024-07-18"
MAX_STEPS = 6
MAX_OUTPUT_TOKENS = 2_000
CHARS_PER_TOKEN = 3.0     # conservative (real ratio is ~4), so we over-estimate
SCHEMA_TOKEN_ALLOWANCE = 2_500


class ToolRequest(BaseModel):
    tool: Literal["get_machine_info", "get_telemetry_summary", "get_telemetry_hourly",
                  "get_errors", "get_maintenance_history"]
    hours: int | None = Field(description="For telemetry tools; null otherwise.")
    days: int | None = Field(description="For get_errors / get_maintenance_history; null otherwise.")
    sensor: Sensor | None = Field(description="For get_telemetry_hourly; null otherwise.")


class AgentStep(BaseModel):
    action: Literal["call_tools", "final"]
    tool_requests: list[ToolRequest] = Field(description="Non-empty when action is call_tools.")
    diagnosis: Diagnosis | None = Field(description="Set only when action is final.")


SYSTEM_PROMPT = f"""You are a maintenance diagnosis agent for an industrial machine fleet.
An alert was raised on one machine. Decide whether a component failure is imminent,
which component(s), and what to do. You only see data from before the alert.

Tools (request several at once if useful):
- get_machine_info(): model and age.
- get_telemetry_summary(hours): per-sensor stats over the last `hours` (max 168), each
  compared with the machine's 30-day baseline (pct_change_vs_baseline, z_vs_baseline).
- get_telemetry_hourly(sensor, hours): raw hourly values for one sensor (max 48 hours).
- get_errors(days): error codes logged in the last `days` (max 90).
- get_maintenance_history(days): component replacements in the last `days` (max 90).

{as_manual()}

Rules for the final diagnosis:
- Every claim must cite the call_id of the tool result it comes from.
- Copy numbers exactly as they appear in the tool result. Do not round or compute new ones.
- For sensor_stat claims, window_hours is the window of the cited call, and direction is
  the sensor's shift vs its 30-day baseline from z_vs_baseline: "up" if z >= {NOTABLE_Z},
  "down" if z <= -{NOTABLE_Z}, otherwise "flat".
- For error_count claims, count only errors in the cited result, and set days to its window.
- Only claim what the data shows. If evidence is weak or missing, say insufficient_evidence.
- components must be empty unless verdict is failure_imminent.

Reply with one JSON object per turn: action "call_tools" with tool_requests, or
action "final" with the diagnosis."""


@dataclass
class AgentRun:
    case_id: str
    model: str
    hide_errors: bool
    diagnosis: dict | None
    status: str                     # "ok" | "max_steps" | "refusal" | "parse_error" | "budget"
    steps: int
    input_tokens: int
    output_tokens: int
    latency_s: float
    tool_calls: list[dict] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    error: str | None = None


def _alert_message(case: Case, hide_errors: bool) -> str:
    msg = (f"ALERT on machine {case.machine_id} at {case.as_of:%Y-%m-%d %H:00}. "
           "Investigate and diagnose.")
    if hide_errors:
        msg += " Note: the error log for this machine may be unavailable."
    return msg


def _estimate_tokens(messages: list[dict]) -> int:
    chars = sum(len(m["content"]) for m in messages)
    return int(chars / CHARS_PER_TOKEN) + SCHEMA_TOKEN_ALLOWANCE + MAX_OUTPUT_TOKENS


def _run_tool(tools: CaseTools, req: ToolRequest) -> dict:
    fns = tools.registry()
    if req.tool == "get_telemetry_summary":
        return fns[req.tool](req.hours or 48)
    if req.tool == "get_telemetry_hourly":
        return fns[req.tool](req.sensor or "", req.hours or 24)
    if req.tool in ("get_errors", "get_maintenance_history"):
        return fns[req.tool](req.days or (2 if req.tool == "get_errors" else 90))
    return fns[req.tool]()


def run_agent(client: OpenAI, ledger: TokenLedger, tools: CaseTools, case: Case,
              model: str = DEFAULT_MODEL) -> AgentRun:
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _alert_message(case, tools.hide_errors)}]
    run = AgentRun(case.case_id, model, tools.hide_errors, None, "max_steps", 0, 0, 0, 0.0)
    t0 = time.monotonic()
    try:
        for step in range(1, MAX_STEPS + 1):
            run.steps = step
            ledger.check(model, _estimate_tokens(messages))
            resp = client.chat.completions.parse(
                model=model, messages=messages, response_format=AgentStep,
                max_completion_tokens=MAX_OUTPUT_TOKENS,
            )
            usage = resp.usage
            ledger.record(model, usage.prompt_tokens, usage.completion_tokens, note=case.case_id)
            run.input_tokens += usage.prompt_tokens
            run.output_tokens += usage.completion_tokens

            msg = resp.choices[0].message
            if msg.refusal:
                run.status, run.error = "refusal", msg.refusal
                break
            parsed: AgentStep | None = msg.parsed
            if parsed is None:
                run.status, run.error = "parse_error", resp.choices[0].finish_reason
                break
            messages.append({"role": "assistant", "content": msg.content})

            if parsed.action == "final":
                if parsed.diagnosis is None:
                    run.status, run.error = "parse_error", "final without diagnosis"
                else:
                    run.diagnosis, run.status = parsed.diagnosis.model_dump(), "ok"
                break

            if step == MAX_STEPS:
                break
            results = [_run_tool(tools, r) for r in parsed.tool_requests]
            if not results:
                results = [{"error": "no tool_requests given; request tools or give final"}]
            note = "" if step < MAX_STEPS - 1 else " This is your last turn: give the final diagnosis."
            messages.append({"role": "user",
                             "content": "TOOL RESULTS:\n" + json.dumps(results) + note})
    except Exception as e:  # budget refusals and API errors end the run, never retry silently
        run.status = "budget" if isinstance(e, BudgetExceeded) else "error"
        run.error = f"{type(e).__name__}: {e}"

    run.latency_s = round(time.monotonic() - t0, 2)
    run.tool_calls = [asdict(c) for c in tools.calls]
    run.transcript = messages
    return run
