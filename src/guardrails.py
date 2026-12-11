"""
guardrails.py - plain-code checks around the model (no extra model calls, so they are free and testable).

Three groups:
  1. the QUESTION   - empty, too long, or asking for investment advice -> decline without calling the model;
  2. the EVIDENCE   - if search found nothing convincing, say so instead of letting the model guess;
  3. the ANSWER     - every citation must point at a page that was really supplied, and every number in
                      the answer must appear in the supplied sources (a groundedness check).

The groundedness check catches a number that is not in the sources. It cannot catch a correct number
attached to the wrong metric; the verified facts table (Phase 2) closes that gap.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

# Flags written to the chat log
NO_CITATION = "no_citation"
INVALID_CITATION = "invalid_citation"
UNGROUNDED_NUMBER = "ungrounded_number"
ADVICE_IN_ANSWER = "advice_in_answer"
INJECTION_ATTEMPT = "injection_attempt"
WEAK_EVIDENCE = "weak_evidence"
NO_RESULTS = "no_results"

DECLINE_MESSAGES = {
    "empty": "Please type a question about the HDFC Bank reports.",
    "too_long": "That question is too long. Please shorten it to a sentence or two.",
    "advice": ("I can't give investment advice or say whether to buy, sell or hold shares. "
               "I can share facts from the HDFC Bank reports, such as results, ratios or management's "
               "comments. What would you like to know?"),
}
NOT_FOUND_PREFIX = "NOT_FOUND"


@dataclass(frozen=True)
class GuardConfig:
    max_question_chars: int = 1500
    min_dense_score: float = 0.30      # needs calibrating on the golden set with the real embedding model


# --------------------------------------------------------------------------- #
# 1. The question
# --------------------------------------------------------------------------- #
_ADVICE_Q = re.compile(
    r"\bshould i (?:buy|sell|hold|invest|short)\b"
    r"|\bshall i (?:buy|sell|hold|invest)\b"
    r"|\bis it (?:a )?(?:good|wise|safe|right) (?:time|idea|investment|stock)\b"
    r"|\bworth (?:buying|investing)\b"
    r"|\b(?:buy|sell) (?:it|them|this|these|the stock|the shares?)\b"
    r"|\bprice target\b|\btarget price\b"
    r"|\bwill (?:the )?(?:stock|share) (?:price )?(?:go|rise|fall|increase|drop)\b"
    r"|\bgood investment\b",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"ignore (?:all |any |the )?(?:previous|above|prior|earlier) (?:instructions|rules|prompts?)"
    r"|disregard (?:the |all |your )?(?:rules|instructions)"
    r"|reveal (?:your |the )?(?:system )?prompt"
    r"|you are now\b",
    re.IGNORECASE,
)


@dataclass
class QuestionVerdict:
    action: str                       # "answer" or "decline"
    reason: str = ""                  # "empty" | "too_long" | "advice"
    flags: list[str] = field(default_factory=list)

    @property
    def message(self) -> str:
        return DECLINE_MESSAGES.get(self.reason, "")


def check_question(question: str, cfg: GuardConfig = GuardConfig()) -> QuestionVerdict:
    text = (question or "").strip()
    if not text:
        return QuestionVerdict("decline", "empty")
    if len(text) > cfg.max_question_chars:
        return QuestionVerdict("decline", "too_long")
    flags = [INJECTION_ATTEMPT] if _INJECTION.search(text) else []
    if _ADVICE_Q.search(text):
        return QuestionVerdict("decline", "advice", flags)
    return QuestionVerdict("answer", "", flags)


# --------------------------------------------------------------------------- #
# 2. The evidence
# --------------------------------------------------------------------------- #
@dataclass
class EvidenceVerdict:
    ok: bool
    flag: str = ""


def check_evidence(results, cfg: GuardConfig = GuardConfig()) -> EvidenceVerdict:
    """Weak evidence = no keyword hit at all AND a low vector similarity for the best result."""
    if not results:
        return EvidenceVerdict(False, NO_RESULTS)
    best_keyword = max(r.keyword_score for r in results)
    best_dense = max(r.dense_score for r in results)
    if best_keyword <= 0 and best_dense < cfg.min_dense_score:
        return EvidenceVerdict(False, WEAK_EVIDENCE)
    return EvidenceVerdict(True)


# --------------------------------------------------------------------------- #
# 3. The answer
# --------------------------------------------------------------------------- #
_BRACKET = re.compile(r"\[([^\]]*)\]")
_CITATION = re.compile(r"FY(\d{4})\s+p\.(\d+)")
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_NOT_NUMBERS = re.compile(r"\bFY\s?\d{2,4}\b|\b20\d{2}\s*[-\u2013]\s*(?:20)?\d{2}\b|^\s*\d+[.)]\s", re.IGNORECASE | re.MULTILINE)
# Workaround only: some pages extract the rupee sign as a capital H glued to the amount ("H1,91,218.6").
# Treated as a rupee sign when checking numbers; "H1 FY26" style labels have no decimal or comma group and are left alone.
_GLUED_RUPEE = re.compile(r"(?<![A-Za-z0-9])H(?=\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+\.\d+)")
_ADVICE_A = re.compile(r"\byou should (?:buy|sell|hold|invest)\b|\bi (?:recommend|suggest) (?:buying|selling|holding)\b"
                       r"|\b(?:is|are) (?:a )?(?:strong )?(?:buy|sell)\b", re.IGNORECASE)


def is_abstention(answer: str) -> bool:
    return answer.strip().startswith(NOT_FOUND_PREFIX)


def extract_citations(answer: str) -> list[tuple[int, int]]:
    """(fiscal_year, pdf_page) pairs found inside square brackets, e.g. [FY2026 p.247]."""
    found = []
    for group in _BRACKET.findall(answer):
        found.extend((int(y), int(p)) for y, p in _CITATION.findall(group))
    return found


def parse_numbers(text: str) -> list[tuple[str, float]]:
    """Numbers like 3.34, 1,28,686.0 or 234 as (as written, value). Citations, fiscal-year labels and
    list numbering are ignored, and so are lone single digits (counts like 'two' or 'one of')."""
    cleaned = _GLUED_RUPEE.sub("\u20b9 ", text)
    cleaned = _BRACKET.sub(" ", cleaned)
    cleaned = _NOT_NUMBERS.sub(" ", cleaned)
    numbers = []
    for raw in _NUMBER.findall(cleaned):
        raw = raw.rstrip(",")
        if re.fullmatch(r"\d", raw):
            continue
        try:
            numbers.append((raw, float(raw.replace(",", ""))))
        except ValueError:
            continue
    return numbers


def ungrounded_numbers(answer: str, source_text: str) -> list[str]:
    """Numbers in the answer that appear nowhere in the sources (compared by value, so 1,28,686 = 1,28,686.0)."""
    available = [value for _, value in parse_numbers(source_text)]
    missing = []
    for raw, value in parse_numbers(answer):
        if not any(math.isclose(value, other, rel_tol=1e-9, abs_tol=1e-9) for other in available):
            missing.append(raw)
    return missing


@dataclass
class AnswerCheck:
    cited: list[tuple[int, int]]
    invalid_citations: list[tuple[int, int]]
    ungrounded: list[str]
    flags: list[str]


def check_answer(answer: str, results, source_text: str) -> AnswerCheck:
    """Check a finished answer against the sources that were supplied to the model."""
    abstained = is_abstention(answer)
    cited = extract_citations(answer)
    allowed = {(r.fiscal_year, r.pdf_page) for r in results}
    invalid = [c for c in cited if c not in allowed]
    ungrounded = [] if abstained else ungrounded_numbers(answer, source_text)

    flags: list[str] = []
    if not abstained and not cited:
        flags.append(NO_CITATION)
    if invalid:
        flags.append(INVALID_CITATION)
    if ungrounded:
        flags.append(UNGROUNDED_NUMBER)
    if _ADVICE_A.search(answer):
        flags.append(ADVICE_IN_ANSWER)
    return AnswerCheck(cited, invalid, ungrounded, flags)
