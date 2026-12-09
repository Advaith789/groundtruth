"""The hydraulic agent's data tools, bound to one cycle.

The agent never sees the cycle number: the rig moved through its conditions in
order (e.g. cycles 1-735 all ran with the cooler at 3%), so the index alone would
leak the label. Tools return only that cycle's sensor data.
"""

from dataclasses import dataclass, field

import duckdb

from groundtruth.agent.tools import ToolCall
from groundtruth.hydraulic.data import FEATURES, SENSORS

DIGITS = 3


@dataclass
class HydTools:
    con: duckdb.DuckDBPyConnection
    cycle: int
    hide_errors: bool = False          # no error log on this rig; kept for the shared loop
    calls: list[ToolCall] = field(default_factory=list)

    def _record(self, name: str, args: dict, result: dict) -> dict:
        call_id = f"call_{len(self.calls) + 1}"
        self.calls.append(ToolCall(call_id, name, args, result))
        return {"call_id": call_id, **result}

    def get_rig_info(self) -> dict:
        return self._record("get_rig_info", {}, {
            "cycle_seconds": 60,
            "components": ["cooler", "valve", "pump", "accumulator"],
            "sensors": {s: {"quantity": q, "unit": u, "hz": n // 60}
                        for s, (q, u, n) in SENSORS.items()},
        })

    def get_cycle_summary(self) -> dict:
        rows = self.con.execute(f"SELECT sensor, {', '.join(FEATURES)} FROM features "
                                "WHERE cycle = ? ORDER BY sensor", [self.cycle]).fetchall()
        return self._record("get_cycle_summary", {}, {"sensors": {
            r[0]: {k: round(v, DIGITS) for k, v in zip(FEATURES, r[1:])} for r in rows}})

    def get_cycle_trace(self, sensor: str, start_second: int = 0, end_second: int = 59) -> dict:
        if sensor not in SENSORS:
            return self._record("get_cycle_trace", {"sensor": sensor},
                                {"error": f"unknown sensor {sensor!r}; one of {list(SENSORS)}"})
        a = max(0, min(59, int(start_second)))
        b = max(a, min(59, int(end_second)))
        rows = self.con.execute("SELECT second, value FROM trace WHERE cycle=? AND sensor=? "
                                "AND second BETWEEN ? AND ? ORDER BY second",
                                [self.cycle, sensor, a, b]).fetchall()
        return self._record("get_cycle_trace",
                            {"sensor": sensor, "start_second": a, "end_second": b},
                            {"sensor": sensor, "unit": SENSORS[sensor][1],
                             "values": [[t, round(v, DIGITS)] for t, v in rows]})

    def registry(self) -> dict:
        return {"get_rig_info": self.get_rig_info,
                "get_cycle_summary": self.get_cycle_summary,
                "get_cycle_trace": self.get_cycle_trace}
