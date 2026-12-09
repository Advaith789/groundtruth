"""Hydraulic FMEA: sensor signatures per component, derived from DEV cycles only.

Chosen from scripts/hyd_derive_fmea.py (whole-cycle features) and a per-second
trace scan. Dev AUC is how well that one signature separates degraded from healthy
cycles. Unlike Azure, the signatures are not equally trustworthy:

  cooler       reliable  (temperature / cooling efficiency, AUC 1.00)
  pump         reliable  (efficiency factor and flow, AUC ~0.99, but small shifts)
  valve        reliable only at the switching moment (PS2 at second 9, AUC 1.00);
               whole-cycle features are weak (best 0.66)
  accumulator  WEAK      (best single signature 0.84): expect uncertainty

Thresholds are raw values in sensor units (as a real FMEA would state them),
computed at runtime from dev stable cycles, so the test split never shapes them.

Feature names: "SENSOR.stat" for whole-cycle stats (mean, std, min, max,
start_mean, end_mean) and "SENSOR@Ns" for the 1 Hz trace value at second N.
"""

from dataclasses import dataclass
from functools import lru_cache

import duckdb
import numpy as np

from groundtruth.hydraulic.data import COMPONENTS, FEATURES, SENSORS, load_cases

RELIABLE_AUC = 0.95


@dataclass(frozen=True)
class Signature:
    component: str
    feature: str         # "TS4.mean" or "PS2@9s"
    direction: str       # direction of the shift when the component is degraded
    dev_auc: float
    meaning: str


SIGNATURES: tuple[Signature, ...] = (
    Signature("cooler", "TS4.mean", "up", 1.00, "return-line oil temperature rises"),
    Signature("cooler", "CE.mean", "down", 1.00, "cooling efficiency drops"),
    Signature("pump", "SE.mean", "down", 0.98, "efficiency factor drops (internal leakage)"),
    Signature("pump", "FS1.end_mean", "down", 0.99, "main flow at end of cycle drops"),
    Signature("valve", "PS2@9s", "down", 1.00, "pressure lags at the valve switching moment"),
    Signature("valve", "PS1@9s", "up", 0.97, "upstream pressure at switching moment"),
    Signature("accumulator", "FS1.start_mean", "up", 0.84, "flow at cycle start (weak)"),
    Signature("accumulator", "PS3@8s", "down", 0.78, "pressure before switching (weak)"),
)


def reliable(comp: str) -> bool:
    return max(s.dev_auc for s in SIGNATURES if s.component == comp) >= RELIABLE_AUC


def feature_value(con: duckdb.DuckDBPyConnection, cycle: int, feature: str) -> float:
    if "@" in feature:
        s, t = feature.split("@")
        return con.execute("SELECT value FROM trace WHERE cycle=? AND sensor=? AND second=?",
                           [cycle, s, int(t.rstrip("s"))]).fetchone()[0]
    s, k = feature.split(".")
    return con.execute(f"SELECT {k} FROM features WHERE cycle=? AND sensor=?", [cycle, s]).fetchone()[0]


@lru_cache(maxsize=4)
def _thresholds_cached(db_path: str) -> dict[str, float]:
    con = duckdb.connect(db_path, read_only=True)
    try:
        return _thresholds(con)
    finally:
        con.close()


def thresholds(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    """Per signature feature: the raw-value cut (sensor units) that best separates degraded
    from healthy dev cycles (balanced accuracy), in the signature's direction."""
    path = con.execute("SELECT path FROM duckdb_databases() WHERE database_name = "
                       "current_database()").fetchone()[0]
    return _thresholds_cached(path)


def _thresholds(con: duckdb.DuckDBPyConnection) -> dict[str, float]:
    dev = load_cases(con, "dev")
    out = {}
    for sig in SIGNATURES:
        x = np.array([feature_value(con, c.cycle, sig.feature) for c in dev])
        y = np.array([dict(c.severity)[sig.component] != "healthy" for c in dev])
        sgn = 1 if sig.direction == "up" else -1
        best, cut = -1.0, 0.0
        vals = np.unique(x)
        for t in (vals[:-1] + vals[1:]) / 2:        # midpoints between observed values
            pred = sgn * x >= sgn * t
            bacc = (pred[y].mean() + (~pred[~y]).mean()) / 2
            if bacc > best:
                best, cut = bacc, float(t)
        out[sig.feature] = round(cut, 3)
    return out


def fires(sig: Signature, value: float, cuts: dict[str, float]) -> bool:
    t = cuts[sig.feature]
    return value >= t if sig.direction == "up" else value <= t


def as_manual(cuts: dict[str, float]) -> str:
    lines = ["Hydraulic rig FMEA (derived from historical labelled cycles). Signature: feature, "
             "direction when degraded, the value at which it fires (sensor units), reliability."]
    for comp in COMPONENTS:
        tag = "reliable" if reliable(comp) else "WEAK - a firing signature is only a hint"
        lines.append(f"- {comp} ({tag}):")
        for s in SIGNATURES:
            if s.component == comp:
                op = ">=" if s.direction == "up" else "<="
                unit = SENSORS[s.feature.replace("@", ".").split(".")[0]][1]
                lines.append(f"    {s.feature} {s.direction}, fires at {op} {cuts[s.feature]} {unit} "
                             f"(historical AUC {s.dev_auc:.2f}): {s.meaning}")
    lines += [
        "- Faults are superimposed: several components can be degraded in the same cycle.",
        "- Feature names: SENSOR.stat is a whole-cycle statistic; SENSOR@Ns is the 1 Hz trace "
        "value at second N of the 60 s cycle.",
        f"- Sensors: {', '.join(f'{s} ({q}, {u})' for s, (q, u, _) in SENSORS.items())}.",
    ]
    return "\n".join(lines)
