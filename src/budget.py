"""
budget.py - a spending cap that survives restarts and is easy to raise.

  * The cap comes from the LLM_BUDGET_USD environment variable (put it in your .env file),
    default $0.50. To keep working after it is reached, raise it, e.g. LLM_BUDGET_USD=1.00.
  * Money spent so far is kept in logs/spend.json, so the cap covers all runs together.
  * Before each model call we check that the WORST CASE cost (full prompt plus the maximum
    reply length) still fits under the cap. After the call we record the real cost.

Prices are dollars per million tokens, read from Anthropic's pricing page in December 2026.
Check them against the Console before relying on the numbers; they can change.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_BUDGET_USD = 0.50
LEDGER_PATH = Path("logs/spend.json")

# model -> [(prompts up to this many input tokens, input $/MTok, output $/MTok), ...]; None = no limit
PRICE_TIERS = {
    "claude-haiku-5-5": [(100_000, 0.10, 0.50), (None, 0.50, 2.50)],
    "claude-sonnet-5-5": [(None, 2.00, 10.00)],
}


class BudgetExceeded(RuntimeError):
    """The next call could take total spending past the cap."""


def budget_cap() -> float:
    raw = os.environ.get("LLM_BUDGET_USD")
    if raw is None or not raw.strip():
        return DEFAULT_BUDGET_USD
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"LLM_BUDGET_USD must be a number like 1.00, not {raw!r}") from None
    if value < 0:
        raise ValueError("LLM_BUDGET_USD cannot be negative")
    return value


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    if model not in PRICE_TIERS:
        raise KeyError(f"No price known for model {model!r}; add it to PRICE_TIERS in budget.py")
    for limit, price_in, price_out in PRICE_TIERS[model]:
        if limit is None or input_tokens <= limit:
            return (input_tokens * price_in + output_tokens * price_out) / 1_000_000
    raise AssertionError("unreachable")


def estimate_tokens(text: str) -> int:
    """A deliberately high estimate (about 3 characters per token) so the cap errs on the safe side."""
    return math.ceil(len(text) / 3)


class Ledger:
    def __init__(self, path: Path = LEDGER_PATH):
        self.path = Path(path)

    def _read(self) -> dict:
        if not self.path.exists():
            return {"total_usd": 0.0, "calls": 0}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {"total_usd": float(data["total_usd"]), "calls": int(data["calls"])}
        except (ValueError, KeyError, TypeError):
            raise RuntimeError(
                f"{self.path} is unreadable. Fix or delete it. (It is deleted on purpose, never reset "
                f"silently, so the spending cap cannot be bypassed by accident.)"
            ) from None

    def total(self) -> float:
        return self._read()["total_usd"]

    def calls(self) -> int:
        return self._read()["calls"]

    def check(self, model: str, prompt_text: str, max_tokens: int) -> float:
        """Raise BudgetExceeded unless the worst-case cost of this call fits. Returns that worst case."""
        worst_case = cost_usd(model, estimate_tokens(prompt_text), max_tokens)
        spent, cap = self.total(), budget_cap()
        if spent + worst_case > cap:
            raise BudgetExceeded(
                f"Budget reached: ${spent:.4f} spent of ${cap:.2f}, and this call could cost up to "
                f"${worst_case:.4f}. To continue, raise the cap, for example LLM_BUDGET_USD=1.00 in your "
                f".env file (or set it in the terminal), then run again."
            )
        return worst_case

    def record(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Add the real cost of a finished call. Returns that cost."""
        cost = cost_usd(model, input_tokens, output_tokens)
        data = self._read()
        data["total_usd"] += cost
        data["calls"] += 1
        data["updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)                      # replace in one step so a crash cannot leave half a file
        return cost
