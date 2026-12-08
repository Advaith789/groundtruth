import pytest

from groundtruth.llm.budget import BudgetExceeded, TokenLedger


def test_rejects_models_outside_free_group(tmp_path):
    ledger = TokenLedger(tmp_path / "l.sqlite")
    for model in ("gpt-4o", "gpt-5", "o3-2025-04-16", "gpt-4o-mini"):  # alias, not dated id
        with pytest.raises(BudgetExceeded):
            ledger.check(model, 100)


def test_allows_free_model_under_cap(tmp_path):
    TokenLedger(tmp_path / "l.sqlite").check("gpt-4o-mini-2024-07-18", 1_000)


def test_rejects_oversized_request(tmp_path):
    with pytest.raises(BudgetExceeded):
        TokenLedger(tmp_path / "l.sqlite").check("gpt-4o-mini-2024-07-18", 50_000)


def test_stops_at_daily_cap(tmp_path):
    ledger = TokenLedger(tmp_path / "l.sqlite", daily_cap=10_000)
    ledger.record("gpt-4o-mini-2024-07-18", 8_000, 1_500)
    with pytest.raises(BudgetExceeded):
        ledger.check("gpt-4o-mini-2024-07-18", 1_000)
