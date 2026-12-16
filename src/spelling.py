"""
spelling.py - fix typos in a question using the index's own vocabulary. No model call, so it is free.

How it works:
  * The vocabulary is every plain word that appears in the indexed reports (taken from the BM25 index),
    with the number of chunks it appears in.
  * A word in the question is left alone if it is in the vocabulary, is ALL CAPS (NIM, CASA, GNPA),
    is short (under 5 letters), or contains digits (FY2026, 3.34).
  * Otherwise it is replaced by the closest vocabulary word, if one is within 1 edit (words up to 7 letters)
    or 2 edits (longer words). Among equally close words the most common one wins.
  * Candidates must start with the same letter as the typo. That keeps it fast and avoids wild guesses,
    but means a typo in the FIRST letter is not fixed.

Every change is returned, so the caller can show "searched as: ..." and log it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class SpellResult:
    text: str
    corrections: list[tuple[str, str]] = field(default_factory=list)   # (as typed, as searched)


def edit_distance(a: str, b: str, limit: int) -> int:
    """Edit distance (insert, delete, replace, swap two neighbours). Returns limit + 1 as soon as it is exceeded."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] | None = None
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            value = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                value = min(value, prev2[j - 2] + 1)
            cur[j] = value
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


class SpellChecker:
    def __init__(self, vocab: dict[str, int], extra_words=(), min_len: int = 5, min_freq: int = 2):
        self.min_len, self.min_freq = min_len, min_freq
        self.known = set(vocab) | {w.lower() for w in extra_words}
        self._by_first: dict[str, list[tuple[str, int]]] = {}
        for word, freq in vocab.items():
            if freq >= min_freq and word.isalpha():
                self._by_first.setdefault(word[0], []).append((word, freq))
        self._word = re.compile(r"(?<![\w.])[A-Za-z]{%d,}(?!\w)" % min_len)

    @classmethod
    def from_searcher(cls, searcher, **kwargs) -> "SpellChecker":
        postings = searcher.bm25.postings            # term -> [(chunk, term frequency), ...]
        vocab = {term: len(rows) for term, rows in postings.items() if term.isalpha()}
        return cls(vocab, **kwargs)

    def _suggest(self, word: str) -> str | None:
        limit = 1 if len(word) <= 7 else 2
        best: tuple[int, int, str] | None = None
        for candidate, freq in self._by_first.get(word[0], []):
            dist = edit_distance(word, candidate, limit)
            if dist > limit:
                continue
            key = (dist, -freq, candidate)
            if best is None or key < best:
                best = key
        return best[2] if best else None

    def correct(self, text: str) -> SpellResult:
        corrections: list[tuple[str, str]] = []

        def fix(match: re.Match) -> str:
            word = match.group(0)
            if word.isupper() or word.lower() in self.known:
                return word
            suggestion = self._suggest(word.lower())
            if not suggestion:
                return word
            corrections.append((word, suggestion))
            return suggestion.capitalize() if word[0].isupper() else suggestion

        return SpellResult(self._word.sub(fix, text), corrections)