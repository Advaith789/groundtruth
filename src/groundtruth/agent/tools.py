"""The agent's data tools.

Every tool is bound to one case's `as_of` time and only ever reads rows with
`datetime < as_of`. The agent cannot pass a time, so it cannot look past the
alert. This is what stops the maintenance-table leak: 743 of 761 failures have
a replacement logged at exactly the failure timestamp.

Every call is recorded in `self.calls` with an id, so later the trust layer can
check that each claim cites a call that really happened and really returned
the data the claim is about.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any

import duckdb

from groundtruth.config import SENSORS
from groundtruth.fmea import RECENT_ERROR_HOURS, direction_of

MAX_TELEMETRY_HOURS = 168   # 7 days
MAX_EVENT_DAYS = 90
BASELINE_DAYS = 30


@dataclass
class ToolCall:
    call_id: str
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class CaseTools:
    con: duckdb.DuckDBPyConnection
    machine_id: int
    as_of: datetime
    hide_errors: bool = False          # "hard mode": agent must reason from telemetry
    calls: list[ToolCall] = field(default_factory=list)

    # ---- helpers -------------------------------------------------------
    def _record(self, name: str, args: dict, result: dict) -> dict:
        call_id = f"call_{len(self.calls) + 1}"
        self.calls.append(ToolCall(call_id, name, args, result))
        return {"call_id": call_id, **result}

    @staticmethod
    def _clamp(value: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, int(value)))

    # ---- tools ---------------------------------------------------------
    def get_machine_info(self) -> dict:
        model, age = self.con.execute(
            "SELECT model, age FROM machines WHERE machineID = ?", [self.machine_id]
        ).fetchone()
        return self._record("get_machine_info", {},
                            {"machine_id": self.machine_id, "model": model, "age_years": age})

    def get_telemetry_summary(self, hours: int = 48) -> dict:
        """Per-sensor stats for the last `hours`, compared with the prior 30-day baseline."""
        hours = self._clamp(hours, 1, MAX_TELEMETRY_HOURS)
        start = self.as_of - timedelta(hours=hours)
        half = self.as_of - timedelta(hours=hours / 2)
        base_start = start - timedelta(days=BASELINE_DAYS)
        sensors = {}
        for s in SENSORS:
            row = self.con.execute(f"""
                SELECT
                  avg({s}) FILTER (WHERE datetime >= ?)                    AS win_mean,
                  stddev_samp({s}) FILTER (WHERE datetime >= ?)            AS win_std,
                  min({s}) FILTER (WHERE datetime >= ?)                    AS win_min,
                  max({s}) FILTER (WHERE datetime >= ?)                    AS win_max,
                  avg({s}) FILTER (WHERE datetime >= ? AND datetime < ?)   AS first_half_mean,
                  avg({s}) FILTER (WHERE datetime >= ?)                    AS second_half_mean,
                  avg({s}) FILTER (WHERE datetime < ?)                     AS base_mean,
                  stddev_samp({s}) FILTER (WHERE datetime < ?)             AS base_std,
                  count(*) FILTER (WHERE datetime >= ?)                    AS n_hours
                FROM telemetry
                WHERE machineID = ? AND datetime >= ? AND datetime < ?
            """, [start, start, start, start, start, half, half, start, start, start,
                  self.machine_id, base_start, self.as_of]).fetchone()
            (w_mean, w_std, w_min, w_max, h1, h2, b_mean, b_std, n) = row
            pct_vs_base = (w_mean - b_mean) / b_mean * 100 if w_mean is not None and b_mean else None
            z_vs_base = (w_mean - b_mean) / b_std if w_mean is not None and b_std else None
            sensors[s] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in {
                "mean": w_mean, "std": w_std, "min": w_min, "max": w_max,
                "first_half_mean": h1, "second_half_mean": h2,
                "baseline_30d_mean": b_mean, "baseline_30d_std": b_std,
                "pct_change_vs_baseline": pct_vs_base, "z_vs_baseline": z_vs_base,
                "n_hours": n,
            }.items()}
            # Stated by the tool so the agent never has to interpret z itself.
            sensors[s]["direction"] = direction_of(sensors[s]["z_vs_baseline"])
        return self._record("get_telemetry_summary", {"hours": hours},
                            {"window_hours": hours, "sensors": sensors})

    def get_telemetry_hourly(self, sensor: str, hours: int = 24) -> dict:
        if sensor not in SENSORS:
            return self._record("get_telemetry_hourly", {"sensor": sensor, "hours": hours},
                                {"error": f"unknown sensor; use one of {list(SENSORS)}"})
        hours = self._clamp(hours, 1, 48)
        rows = self.con.execute(f"""
            SELECT datetime, {sensor} FROM telemetry
            WHERE machineID = ? AND datetime >= ? AND datetime < ? ORDER BY datetime
        """, [self.machine_id, self.as_of - timedelta(hours=hours), self.as_of]).fetchall()
        return self._record("get_telemetry_hourly", {"sensor": sensor, "hours": hours},
                            {"sensor": sensor,
                             "values": [[f"{t:%Y-%m-%d %H:00}", round(v, 2)] for t, v in rows]})

    def get_errors(self, days: int = 2) -> dict:
        days = self._clamp(days, 1, MAX_EVENT_DAYS)
        if self.hide_errors:
            return self._record("get_errors", {"days": days},
                                {"error": "error log unavailable for this machine"})
        rows = self.con.execute("""
            SELECT datetime, errorID FROM errors
            WHERE machineID = ? AND datetime >= ? AND datetime < ? ORDER BY datetime
        """, [self.machine_id, self.as_of - timedelta(days=days), self.as_of]).fetchall()
        return self._record("get_errors", {"days": days},
                            {"errors": [[f"{t:%Y-%m-%d %H:00}", e] for t, e in rows]})

    def get_maintenance_history(self, days: int = 90) -> dict:
        days = self._clamp(days, 1, MAX_EVENT_DAYS)
        rows = self.con.execute("""
            SELECT datetime, comp FROM maint
            WHERE machineID = ? AND datetime >= ? AND datetime < ? ORDER BY datetime
        """, [self.machine_id, self.as_of - timedelta(days=days), self.as_of]).fetchall()
        return self._record("get_maintenance_history", {"days": days},
                            {"replacements": [[f"{t:%Y-%m-%d %H:00}", c] for t, c in rows]})

    # Name -> method, for the agent loop.
    def registry(self) -> dict:
        return {
            "get_machine_info": self.get_machine_info,
            "get_telemetry_summary": self.get_telemetry_summary,
            "get_telemetry_hourly": self.get_telemetry_hourly,
            "get_errors": self.get_errors,
            "get_maintenance_history": self.get_maintenance_history,
        }
