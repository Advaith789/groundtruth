"""The verifier used in the agent's repair loop: grounding + FMEA rules.

Its reasons are fed back to the agent. Note the trade-off: once the agent is
repaired against these checks, passing them says less about correctness
(Goodhart). So repaired runs are always judged by the golden labels, and the
checks' catch rate is reported on the *initial* answers.
"""

from collections.abc import Callable

import duckdb

from groundtruth.data.cases import Case
from groundtruth.trust.grounding import check_grounding
from groundtruth.trust.rules import check_rules


def make_verifier(con: duckdb.DuckDBPyConnection, case: Case) -> Callable[[dict], list[str]]:
    def verify(run: dict) -> list[str]:
        return check_grounding(run, con, case).reasons + check_rules(run, con, case).violations
    return verify
