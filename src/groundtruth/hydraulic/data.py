"""UCI Hydraulic Systems (dataset 447): loader, features, leak-free split, golden cases.

Real sensors on a hydraulic test rig. Each row of a raw file is one 60-second load
cycle; profile.txt gives the condition of four components per cycle. Faults are
superimposed: most cycles have 2-4 components degraded at once.

Leakage: the rig holds each condition combination for ~10 consecutive cycles, so
neighbouring cycles are near-copies. We therefore split by *condition combination*
(all cycles sharing the same cooler/valve/pump/accumulator setting go to the same
side). Every test case is a combination the dev side never saw.

Everything lives in its own DuckDB file (data/hydraulic.duckdb, gitignored).
"""

import random
from dataclasses import dataclass

import duckdb
import numpy as np

from groundtruth.config import DATA_DIR, RAW_DIR, SPLIT_SEED, TEST_FRACTION

HYD_RAW = RAW_DIR / "hydraulic"
HYD_DB = DATA_DIR / "hydraulic.duckdb"

# sensor -> (physical quantity, unit, samples per 60 s cycle)
SENSORS: dict[str, tuple[str, str, int]] = {
    "PS1": ("pressure", "bar", 6000), "PS2": ("pressure", "bar", 6000),
    "PS3": ("pressure", "bar", 6000), "PS4": ("pressure", "bar", 6000),
    "PS5": ("pressure", "bar", 6000), "PS6": ("pressure", "bar", 6000),
    "EPS1": ("motor power", "W", 6000),
    "FS1": ("volume flow", "l/min", 600), "FS2": ("volume flow", "l/min", 600),
    "TS1": ("temperature", "C", 60), "TS2": ("temperature", "C", 60),
    "TS3": ("temperature", "C", 60), "TS4": ("temperature", "C", 60),
    "VS1": ("vibration", "mm/s", 60),
    "CE": ("cooling efficiency (virtual)", "%", 60),
    "CP": ("cooling power (virtual)", "kW", 60),
    "SE": ("efficiency factor", "%", 60),
}
FEATURES = ("mean", "std", "min", "max", "start_mean", "end_mean")
EDGE_FRACTION = 0.10   # start_mean / end_mean = mean of the first / last 10% of the cycle

COMPONENTS = ("cooler", "valve", "pump", "accumulator")
HEALTHY = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}
# Raw condition value -> severity. From the dataset documentation.
SEVERITY = {
    "cooler": {100: "healthy", 20: "degraded", 3: "critical"},        # % efficiency
    "valve": {100: "healthy", 90: "degraded", 80: "degraded", 73: "critical"},  # % switching
    "pump": {0: "healthy", 1: "degraded", 2: "critical"},             # internal leakage
    "accumulator": {130: "healthy", 115: "degraded", 100: "degraded", 90: "critical"},  # bar
}


@dataclass(frozen=True)
class HydCase:
    case_id: str
    cycle: int                            # 1-based row number in the raw files
    label: tuple[str, ...]                # degraded components, in COMPONENTS order
    severity: tuple[tuple[str, str], ...]  # (component, healthy|degraded|critical)
    split: str
    kind: str                             # "failure" (>=1 degraded) | "normal"


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    if not HYD_DB.exists():
        raise FileNotFoundError(f"{HYD_DB} not found. Run: python scripts/hyd_build_db.py")
    return duckdb.connect(str(HYD_DB), read_only=read_only)


def _load_matrix(sensor: str) -> np.ndarray:
    m = np.loadtxt(HYD_RAW / f"{sensor}.txt", dtype=np.float64)
    if m.shape[1] != SENSORS[sensor][2]:
        raise ValueError(f"{sensor}: expected {SENSORS[sensor][2]} samples, got {m.shape[1]}")
    return m


def cycle_features(m: np.ndarray) -> dict[str, np.ndarray]:
    """Per-cycle summary features of one sensor matrix (rows = cycles)."""
    k = max(1, int(m.shape[1] * EDGE_FRACTION))
    return {"mean": m.mean(1), "std": m.std(1), "min": m.min(1), "max": m.max(1),
            "start_mean": m[:, :k].mean(1), "end_mean": m[:, -k:].mean(1)}


def split_combos(profile: np.ndarray, seed: int = SPLIT_SEED,
                 test_fraction: float = TEST_FRACTION) -> dict[tuple, str]:
    combos = sorted({tuple(int(x) for x in row[:4]) for row in profile})
    random.Random(seed).shuffle(combos)
    n_test = round(len(combos) * test_fraction)
    return {c: ("test" if i < n_test else "dev") for i, c in enumerate(combos)}


def label_of(cond: dict[str, int]) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    sev = tuple((c, SEVERITY[c][cond[c]]) for c in COMPONENTS)
    return tuple(c for c, s in sev if s != "healthy"), sev


def build_db() -> dict[str, int]:
    """(Re)build the hydraulic DuckDB: profile, per-cycle features, 1 Hz traces, cases."""
    profile = np.loadtxt(HYD_RAW / "profile.txt", dtype=np.float64)
    n = len(profile)
    cycles = np.arange(1, n + 1)
    feat_rows, trace_rows = [], []
    for s, (_, _, rate) in SENSORS.items():
        m = _load_matrix(s)
        if len(m) != n:
            raise ValueError(f"{s}: {len(m)} cycles, profile has {n}")
        f = cycle_features(m)
        feat_rows.append(np.column_stack([cycles] + [f[k] for k in FEATURES]))
        per_sec = m.reshape(n, 60, rate // 60).mean(2)      # 1 Hz trace
        trace_rows.append((s, per_sec))

    HYD_DB.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(HYD_DB))
    con.execute("CREATE OR REPLACE TABLE profile (cycle INTEGER, cooler INTEGER, valve INTEGER, "
                "pump INTEGER, accumulator INTEGER, stable BOOLEAN)")
    con.executemany("INSERT INTO profile VALUES (?, ?, ?, ?, ?, ?)",
                    [(int(c), *map(int, p[:4]), int(p[4]) == 0) for c, p in zip(cycles, profile)])

    cols = ", ".join(f"{k} DOUBLE" for k in FEATURES)
    con.execute(f"CREATE OR REPLACE TABLE features (cycle INTEGER, sensor VARCHAR, {cols})")
    for s, arr in zip(SENSORS, feat_rows):
        con.executemany(f"INSERT INTO features VALUES (?, '{s}', {', '.join('?' * len(FEATURES))})",
                        [(int(r[0]), *map(float, r[1:])) for r in arr])

    con.execute("CREATE OR REPLACE TABLE trace (cycle INTEGER, sensor VARCHAR, "
                "second INTEGER, value DOUBLE)")
    for s, per_sec in trace_rows:
        rows = [(int(c), s, t, float(per_sec[i, t])) for i, c in enumerate(cycles) for t in range(60)]
        con.executemany("INSERT INTO trace VALUES (?, ?, ?, ?)", rows)

    cases = build_cases(profile)
    save_cases(con, cases)
    counts = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
              for t in ("profile", "features", "trace", "cases")}
    con.close()
    return counts


def build_cases(profile: np.ndarray) -> list[HydCase]:
    """One case per *stable* cycle (unstable cycles may not reflect the set condition)."""
    side = split_combos(profile)
    out = []
    for i, p in enumerate(profile):
        if int(p[4]) != 0:
            continue
        cond = dict(zip(COMPONENTS, map(int, p[:4])))
        label, sev = label_of(cond)
        out.append(HydCase(f"c{i + 1:04d}", i + 1, label, sev,
                           side[tuple(int(x) for x in p[:4])], "failure" if label else "normal"))
    return out


def save_cases(con: duckdb.DuckDBPyConnection, cases: list[HydCase]) -> None:
    con.execute("CREATE OR REPLACE TABLE cases (case_id VARCHAR, cycle INTEGER, label VARCHAR[], "
                "severity VARCHAR[], split VARCHAR, kind VARCHAR)")
    con.executemany("INSERT INTO cases VALUES (?, ?, ?, ?, ?, ?)",
                    [(c.case_id, c.cycle, list(c.label), [f"{a}:{b}" for a, b in c.severity],
                      c.split, c.kind) for c in cases])


def load_cases(con: duckdb.DuckDBPyConnection, split: str | None = None) -> list[HydCase]:
    q = "SELECT case_id, cycle, label, severity, split, kind FROM cases"
    rows = con.execute(q + (" WHERE split = ?" if split else "") + " ORDER BY cycle",
                       [split] if split else []).fetchall()
    return [HydCase(cid, cyc, tuple(lab), tuple(tuple(s.split(":")) for s in sev), sp, k)
            for cid, cyc, lab, sev, sp, k in rows]


def feature_matrix(con: duckdb.DuckDBPyConnection, cycles: list[int]) -> tuple[np.ndarray, list[str]]:
    """Rows = cycles (in the given order), columns = 'SENSOR.feature'."""
    names = [f"{s}.{k}" for s in SENSORS for k in FEATURES]
    df = con.execute(f"SELECT cycle, sensor, {', '.join(FEATURES)} FROM features "
                     "WHERE cycle IN (SELECT unnest(?))", [cycles]).fetchall()
    idx = {c: i for i, c in enumerate(cycles)}
    col = {s: j for j, s in enumerate(SENSORS)}
    X = np.full((len(cycles), len(names)), np.nan)
    for row in df:
        j = col[row[1]] * len(FEATURES)
        X[idx[row[0]], j:j + len(FEATURES)] = row[2:]
    return X, names
