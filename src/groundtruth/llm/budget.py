"""Zero-spend guard for OpenAI calls.

Rules, enforced before every request:
1. Only models in OpenAI's complimentary small-model group are allowed.
2. A local ledger counts tokens per UTC day. We stop at DAILY_CAP, well below
   the free allowance (2.5M/day on the Build tier). OpenAI bills a request in
   full if it crosses the allowance, so each request must fit under the cap
   *including* its worst-case output before it is sent.

What this guard cannot see: whether your org is actually enrolled in the
complimentary program, and tokens used by anything else on the same key.
Check the "You're enrolled for complimentary daily tokens" text on the
data-sharing settings page before the first real run.

Source: help.openai.com/en/articles/10306912 (read 2026-12-08).
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from groundtruth.config import RUNS_DIR

# Dated snapshot ids exactly as listed in the small-model group on the help page.
FREE_SMALL_MODELS = frozenset({
    "gpt-4o-mini-2024-07-18",
    "gpt-4.1-mini-2025-04-14",
    "gpt-4.1-nano-2025-04-14",
    "gpt-5-mini-2025-08-07",
    "gpt-5-nano-2025-08-07",
    "gpt-5.4-mini-2026-03-17",
    "gpt-5.4-nano-2026-03-17",
})

FREE_DAILY_ALLOWANCE = 2_500_000   # Build tier, small-model group, shared
DAILY_CAP = 1_000_000              # our own hard stop: 40% of the allowance
MAX_REQUEST_TOKENS = 30_000        # refuse any single request estimated above this


class BudgetExceeded(RuntimeError):
    pass


class TokenLedger:
    def __init__(self, path: Path | None = None, daily_cap: int = DAILY_CAP):
        self.path = path or RUNS_DIR / "token_ledger.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.daily_cap = daily_cap
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS usage (
                ts TEXT, utc_day TEXT, model TEXT,
                input_tokens INTEGER, output_tokens INTEGER, note TEXT)""")

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def used_today(self) -> int:
        with self._conn() as c:
            row = c.execute("SELECT coalesce(sum(input_tokens + output_tokens), 0) "
                            "FROM usage WHERE utc_day = ?", [self._today()]).fetchone()
        return int(row[0])

    def check(self, model: str, estimated_tokens: int) -> None:
        """Raise unless this request is allowed. Call before every request."""
        if model not in FREE_SMALL_MODELS:
            raise BudgetExceeded(f"{model!r} is not in the free small-model allowlist")
        if estimated_tokens > MAX_REQUEST_TOKENS:
            raise BudgetExceeded(f"request estimated at {estimated_tokens} tokens "
                                 f"> per-request cap {MAX_REQUEST_TOKENS}")
        used = self.used_today()
        if used + estimated_tokens > self.daily_cap:
            raise BudgetExceeded(f"daily cap reached: {used} used + {estimated_tokens} "
                                 f"estimated > {self.daily_cap} (resets 00:00 UTC)")

    def record(self, model: str, input_tokens: int, output_tokens: int, note: str = "") -> None:
        with self._conn() as c:
            c.execute("INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?)",
                      [datetime.now(timezone.utc).isoformat(), self._today(), model,
                       input_tokens, output_tokens, note])
