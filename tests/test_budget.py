"""Tests for src/budget.py. Run with:  pytest -v"""

import json

import pytest

import budget
from budget import BudgetExceeded, Ledger

HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"


@pytest.fixture(autouse=True)
def no_budget_env(monkeypatch):
    monkeypatch.delenv("LLM_BUDGET_USD", raising=False)


# --- cap ---------------------------------------------------------------------------------
def test_default_cap_and_environment_override(monkeypatch):
    assert budget.budget_cap() == 0.50
    monkeypatch.setenv("LLM_BUDGET_USD", "1.25")
    assert budget.budget_cap() == 1.25
    monkeypatch.setenv("LLM_BUDGET_USD", "  ")
    assert budget.budget_cap() == 0.50


@pytest.mark.parametrize("bad", ["abc", "$1", "-2"])
def test_invalid_cap_values_are_rejected_clearly(monkeypatch, bad):
    monkeypatch.setenv("LLM_BUDGET_USD", bad)
    with pytest.raises(ValueError, match="LLM_BUDGET_USD"):
        budget.budget_cap()


# --- prices ------------------------------------------------------------------------------
def test_cost_for_known_models():
    assert budget.cost_usd(HAIKU, 100_000, 0) == pytest.approx(0.01)          # $0.10 per million input tokens
    assert budget.cost_usd(HAIKU, 0, 1_000_000) == pytest.approx(0.50)
    assert budget.cost_usd(HAIKU, 4000, 300) == pytest.approx(0.0004 + 0.00015)
    assert budget.cost_usd(SONNET, 1000, 1000) == pytest.approx(0.002 + 0.010)


def test_haiku_price_rises_for_very_long_prompts():
    assert budget.cost_usd(HAIKU, 100_000, 0) == pytest.approx(0.01)
    assert budget.cost_usd(HAIKU, 100_001, 0) == pytest.approx(100_001 * 0.50 / 1_000_000)


def test_unknown_model_is_an_error_not_free():
    with pytest.raises(KeyError, match="No price known"):
        budget.cost_usd("claude-mystery", 10, 10)


def test_token_estimate_errs_on_the_high_side():
    assert budget.estimate_tokens("a" * 300) == 100
    assert budget.estimate_tokens("") == 0
    assert budget.estimate_tokens("ab") == 1


# --- ledger ------------------------------------------------------------------------------
def test_ledger_starts_at_zero_and_accumulates_across_instances(tmp_path):
    path = tmp_path / "logs" / "spend.json"
    ledger = Ledger(path)
    assert ledger.total() == 0 and ledger.calls() == 0
    first = ledger.record(HAIKU, 10_000, 500)
    second = Ledger(path).record(HAIKU, 20_000, 100)           # a fresh object sees the same file
    assert first == pytest.approx(0.00125) and second == pytest.approx(0.00205)
    assert Ledger(path).total() == pytest.approx(first + second) and Ledger(path).calls() == 2
    assert json.loads(path.read_text(encoding="utf-8"))["updated"]
    assert not path.with_suffix(".tmp").exists()


def test_check_allows_a_call_that_fits_and_returns_the_worst_case(tmp_path):
    worst = Ledger(tmp_path / "s.json").check(HAIKU, "x" * 3000, 500)
    assert worst == pytest.approx(budget.cost_usd(HAIKU, 1000, 500))


def test_check_refuses_when_the_worst_case_would_pass_the_cap_and_says_how_to_raise_it(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BUDGET_USD", "0.01")
    ledger = Ledger(tmp_path / "s.json")
    ledger.record(HAIKU, 90_000, 0)                            # $0.009 spent
    with pytest.raises(BudgetExceeded) as err:
        ledger.check(HAIKU, "x" * 30_000, 1000)                # worst case about $0.0015 more
    message = str(err.value)
    assert "LLM_BUDGET_USD=1.00" in message and "$0.0090 spent of $0.01" in message


def test_raising_the_cap_lets_work_continue(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BUDGET_USD", "0.01")
    ledger = Ledger(tmp_path / "s.json")
    ledger.record(HAIKU, 90_000, 0)
    with pytest.raises(BudgetExceeded):
        ledger.check(HAIKU, "x" * 30_000, 1000)
    monkeypatch.setenv("LLM_BUDGET_USD", "1.00")
    assert ledger.check(HAIKU, "x" * 30_000, 1000) > 0


def test_call_exactly_at_the_cap_is_allowed(tmp_path, monkeypatch):
    worst = budget.cost_usd(HAIKU, 1000, 500)
    monkeypatch.setenv("LLM_BUDGET_USD", repr(worst))
    assert Ledger(tmp_path / "s.json").check(HAIKU, "x" * 3000, 500) == pytest.approx(worst)


def test_unreadable_ledger_is_an_error_never_a_silent_reset(tmp_path):
    path = tmp_path / "s.json"
    path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="unreadable"):
        Ledger(path).total()
    path.write_text(json.dumps({"calls": 1}), encoding="utf-8")        # missing the total
    with pytest.raises(RuntimeError, match="unreadable"):
        Ledger(path).check(HAIKU, "hello", 10)
