"""Structured output for the hydraulic agent: typed, checkable claims plus a diagnosis."""

from typing import Literal

from pydantic import BaseModel, Field

HComponent = Literal["cooler", "valve", "pump", "accumulator"]
HSensor = Literal["PS1", "PS2", "PS3", "PS4", "PS5", "PS6", "EPS1", "FS1", "FS2",
                  "TS1", "TS2", "TS3", "TS4", "VS1", "CE", "CP", "SE"]
HStat = Literal["mean", "std", "min", "max", "start_mean", "end_mean"]


class HydClaim(BaseModel):
    """One checkable fact about this cycle. Fill only the fields that match `kind`."""

    kind: Literal["cycle_stat", "trace_value"]
    source_call_id: str = Field(description="The call_id of the tool result this claim comes from.")
    statement: str = Field(description="The claim in plain words.")
    sensor: HSensor
    stat: HStat | None = Field(description="cycle_stat only, e.g. mean; null for trace_value.")
    second: int | None = Field(description="trace_value only: the second (0-59); else null.")
    value: float = Field(description="Copied exactly from the cited tool result.")


class HydDiagnosis(BaseModel):
    verdict: Literal["degradation_found", "all_healthy", "insufficient_evidence"]
    components: list[HComponent] = Field(
        description="Components that are degraded. Empty unless verdict is degradation_found.")
    claims: list[HydClaim]
    recommended_action: Literal["replace_component", "inspect_component",
                                "continue_monitoring", "escalate_to_engineer"]
    confidence: float = Field(description="Your probability (0 to 1) that this diagnosis is correct.")
    rationale: str


class HydToolRequest(BaseModel):
    tool: Literal["get_rig_info", "get_cycle_summary", "get_cycle_trace"]
    sensor: HSensor | None = Field(description="For get_cycle_trace; null otherwise.")
    start_second: int | None = Field(description="For get_cycle_trace (0-59); null otherwise.")
    end_second: int | None = Field(description="For get_cycle_trace (0-59); null otherwise.")


class HydStep(BaseModel):
    action: Literal["call_tools", "final"]
    tool_requests: list[HydToolRequest] = Field(description="Non-empty when action is call_tools.")
    diagnosis: HydDiagnosis | None = Field(description="Set only when action is final.")
