"""Structured output the agent must return.

The point of this schema is that every piece of evidence is a typed claim that
names the tool call it came from. That makes grounding a deterministic check
(compare the claim to SQL) instead of asking another LLM whether it "sounds right".
"""

from typing import Literal

from pydantic import BaseModel, Field

Component = Literal["comp1", "comp2", "comp3", "comp4"]
Sensor = Literal["volt", "rotate", "pressure", "vibration"]
SensorStat = Literal[
    "mean", "std", "min", "max", "first_half_mean", "second_half_mean",
    "baseline_30d_mean", "pct_change_vs_baseline", "z_vs_baseline",
]


class Claim(BaseModel):
    """One checkable fact. Fill only the fields that match `kind`; set the rest to null."""

    kind: Literal["sensor_stat", "error_count", "last_replacement"]
    source_call_id: str = Field(description="The call_id of the tool result this claim comes from.")
    statement: str = Field(description="The claim in plain words.")
    # sensor_stat: e.g. vibration mean over the last 48h is 52.3
    sensor: Sensor | None
    stat: SensorStat | None
    window_hours: int | None
    value: float | None
    direction: Literal["up", "down", "flat"] | None = Field(
        description="sensor_stat only: shift vs 30-day baseline per z_vs_baseline.")
    # error_count: e.g. error1 occurred 3 times in the last 2 days
    error_id: Literal["error1", "error2", "error3", "error4", "error5"] | None = Field(
        description="error_count only: the code counted, or null for all codes combined "
                    "(e.g. 'no errors in the last 2 days' is error_id=null, days=2, count=0).")
    days: int | None
    count: int | None
    # last_replacement: e.g. comp2 was last replaced on 2015-03-01
    component: Component | None
    date: str | None = Field(description="YYYY-MM-DD for last_replacement claims.")


class Diagnosis(BaseModel):
    verdict: Literal["failure_imminent", "no_failure", "insufficient_evidence"]
    components: list[Component] = Field(
        description="Components expected to fail. Empty unless verdict is failure_imminent.")
    claims: list[Claim]
    recommended_action: Literal["replace_component", "inspect_component",
                                "continue_monitoring", "escalate_to_engineer"]
    confidence: float = Field(description="Your probability (0 to 1) that this diagnosis is correct.")
    rationale: str
