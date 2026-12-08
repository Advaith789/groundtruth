"""Non-LLM baseline: map recent error codes to components.

The mapping is learned from dev-split failures only, so the test split stays
untouched. If this simple rule already scores high, raw agent accuracy proves
little, and the project's value has to come from what the trust layer catches.
"""

from collections import Counter, defaultdict
from datetime import timedelta

import duckdb

from groundtruth.config import WINDOW_HOURS
from groundtruth.data.cases import Case


def _recent_errors(con: duckdb.DuckDBPyConnection, case: Case) -> list[str]:
    rows = con.execute("""
        SELECT errorID FROM errors
        WHERE machineID = ? AND datetime >= ? AND datetime < ?
    """, [case.machine_id, case.as_of - timedelta(hours=WINDOW_HOURS), case.as_of]).fetchall()
    return [r[0] for r in rows]


def learn_mapping(con: duckdb.DuckDBPyConnection, dev_cases: list[Case]) -> dict[str, str]:
    """For each error code, the component it most often precedes in dev failures."""
    assoc: dict[str, Counter] = defaultdict(Counter)
    for c in dev_cases:
        if c.kind != "failure":
            continue
        for err in set(_recent_errors(con, c)):
            for comp in c.label:
                assoc[err][comp] += 1
    return {err: counts.most_common(1)[0][0] for err, counts in sorted(assoc.items())}


def predict(con: duckdb.DuckDBPyConnection, case: Case, mapping: dict[str, str]) -> tuple[str, ...]:
    return tuple(sorted({mapping[e] for e in _recent_errors(con, case) if e in mapping}))
