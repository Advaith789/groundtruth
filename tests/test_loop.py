"""The agent loop, driven by a fake client. No network, no tokens."""

from types import SimpleNamespace

from groundtruth.agent.loop import AgentStep, run_agent
from groundtruth.agent.tools import CaseTools
from groundtruth.llm.budget import TokenLedger


class FakeClient:
    """Returns scripted AgentSteps in order, like chat.completions.parse would."""

    def __init__(self, steps: list[AgentStep]):
        self.steps = list(steps)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))

    def _parse(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot
        step = self.steps.pop(0)
        msg = SimpleNamespace(refusal=None, parsed=step, content=step.model_dump_json())
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")],
                               usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20))


def _final(components):
    return AgentStep.model_validate({
        "action": "final", "tool_requests": [],
        "diagnosis": {"verdict": "failure_imminent" if components else "no_failure",
                      "components": components, "claims": [],
                      "recommended_action": "inspect_component", "confidence": 0.7,
                      "rationale": "test"},
    })


def test_tool_then_final(con, cases, tmp_path):
    case = next(c for c in cases if c.kind == "failure")
    call = AgentStep.model_validate({"action": "call_tools", "diagnosis": None, "tool_requests": [
        {"tool": "get_errors", "hours": None, "days": 2, "sensor": None},
        {"tool": "get_telemetry_summary", "hours": 24, "days": None, "sensor": None}]})
    client = FakeClient([call, _final(list(case.label))])
    ledger = TokenLedger(tmp_path / "l.sqlite")
    run = run_agent(client, ledger, CaseTools(con, case.machine_id, case.as_of), case)

    assert run.status == "ok" and run.steps == 2
    assert [c["name"] for c in run.tool_calls] == ["get_errors", "get_telemetry_summary"]
    assert run.input_tokens == 200 and ledger.used_today() == 240
    assert "TOOL RESULTS" in client.requests[1]["messages"][-1]["content"]


def test_non_free_model_never_reaches_api(con, cases, tmp_path):
    case = cases[0]
    client = FakeClient([_final([])])
    run = run_agent(client, TokenLedger(tmp_path / "l.sqlite"),
                    CaseTools(con, case.machine_id, case.as_of), case, model="gpt-4o")
    assert run.status == "budget" and client.requests == []
