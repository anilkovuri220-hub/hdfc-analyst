"""
search.py - hybrid search over the index.

How a question is answered:
  1. dense search   - the question is embedded and compared with every chunk vector;
  2. keyword search - BM25 over the chunk text (catches exact terms like "NIM" or "3.34");
  3. fusion         - the two ranked lists are merged with reciprocal rank fusion (RRF);
  4. grouping       - children of the same parent are merged, and the PARENT text is returned,
                      because that is what the model reads.
Filters (company, fiscal year, document type, document, chunk type) are applied BEFORE ranking,
so a question about FY2026 never competes with FY2025 pages.
Every call also returns timings per stage (for latency tracking).

Usage (run from the project root, after indexer.py):
    python src/search.py "net interest margin" --year 2026
    python src/search.py "gross NPA" --doc-type annual_report --top 8 --show-parent
    python src/search.py "NIM" --embedder stub
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from chunker import PROCESSED_DIR, load_parents
from embed import get_embedder
from indexer import INDEX_DIR, Index, load_index

# Keeps numbers whole: "3.34", "1,28,686.0", "p.247", "fy2026" are each one token.
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")
FILTER_FIELDS = ("company", "fiscal_year", "doc_type", "doc_id", "chunk_type")


_FY_RE = re.compile(r"\bFY\s?(20\d{2}|\d{2})\b", re.IGNORECASE)
_YEAR_RANGE_RE = re.compile(r"(?<!\d)(20\d{2})\s*[-\u2013]\s*(?:20)?(\d{2})(?!\d)")


def infer_fiscal_years(question: str) -> list[int]:
    """Fiscal years named in a question, e.g. 'FY2026', 'FY26' or '2025-26' -> 2026.

    Only explicit forms count; a bare '2026' is ambiguous and ignored. Years the question
    only implies (the middle of 'FY2023 to FY2026') are not filled in."""
    years: set[int] = set()
    for m in _FY_RE.finditer(question):
        value = m.group(1)
        years.add(int(value) if len(value) == 4 else 2000 + int(value))
    for m in _YEAR_RANGE_RE.finditer(question):
        first, second = int(m.group(1)), int(m.group(2))
        if second == (first + 1) % 100:               # a fiscal year spans two consecutive calendar years
            years.add(first + 1)
    return sorted(years)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class BM25:
    """Plain BM25 over a list of texts, using an inverted index."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.n = k1, b, len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(self.n, dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len[i] = len(tokens)
            for term, tf in Counter(tokens).items():
                self.postings[term].append((i, tf))
        self.avg_len = float(self.doc_len.mean()) if self.n else 1.0

    def scores(self, query: str, mask: np.ndarray | None = None) -> np.ndarray:
        scores = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = tf + self.k1 * (1 - self.b + self.b * self.doc_len[i] / self.avg_len)
                scores[i] += idf * tf * (self.k1 + 1) / norm
        if mask is not None:
            scores = np.where(mask, scores, 0.0)
        return scores


@dataclass
class Result:
    parent_id: str
    doc_id: str
    company: str
    fiscal_year: int | None
    doc_type: str
    pdf_page: int
    printed_page: str | None
    section: str
    heading: str
    chunk_type: str
    header: str
    text: str                      # the parent text the model should read
    score: float
    matched_chunk_ids: list[str]
    matched_text: str              # the best matching child chunk
    found_by: list[str]            # "dense", "bm25" or both
    dense_score: float             # best cosine similarity among the matched children (-1 to 1)
    keyword_score: float           # best BM25 score among the matched children (0 = no keyword hit)

    @property
    def citation(self) -> str:
        year = f"FY{self.fiscal_year}" if self.fiscal_year else self.doc_id
        return f"{year} p.{self.pdf_page}"


@dataclass
class SearchOutput:
    results: list[Result]
    timings: dict = field(default_factory=dict)


def _top_indices(scores: np.ndarray, k: int, valid: np.ndarray) -> list[int]:
    """Indices of the k best scores among `valid` entries, best first (ties broken by position)."""
    candidates = np.flatnonzero(valid)
    if candidates.size == 0 or k <= 0:
        return []
    order = np.lexsort((candidates, -scores[candidates]))
    return [int(i) for i in candidates[order][:k]]


class Searcher:
    def __init__(self, index: Index, embedder, processed_dir: Path = PROCESSED_DIR):
        self.index = index
        self.embedder = embedder
        self.processed_dir = processed_dir
        self.bm25 = BM25([c["embed_text"] for c in index.chunks])
        self._parents: dict[str, dict] = {}

    def _parent(self, doc_id: str, parent_id: str) -> dict:
        if doc_id not in self._parents:
            self._parents[doc_id] = load_parents(doc_id, self.processed_dir)
        return self._parents[doc_id][parent_id]

    def _mask(self, filters: dict) -> np.ndarray:
        mask = np.ones(len(self.index.chunks), dtype=bool)
        for name, wanted in filters.items():
            if name not in FILTER_FIELDS:
                raise ValueError(f"Unknown filter {name!r}; use one of {FILTER_FIELDS}")
            if wanted is None:
                continue
            allowed = set(wanted) if isinstance(wanted, (list, tuple, set)) else {wanted}
            mask &= np.array([c.get(name) in allowed for c in self.index.chunks], dtype=bool)
        return mask

    def search(
        self,
        query: str,
        top_n: int = 5,
        k_dense: int = 30,
        k_bm25: int = 30,
        rrf_k: int = 60,
        **filters,
    ) -> SearchOutput:
        timings = dict.fromkeys(("embed", "dense", "bm25", "fuse", "parents", "total"), 0.0)
        start = time.perf_counter()
        if not query.strip():
            return SearchOutput([], timings)
        mask = self._mask(filters)

        t = time.perf_counter()
        qvec = self.embedder.embed_queries([query])[0]
        timings["embed"] = time.perf_counter() - t

        t = time.perf_counter()
        sims = self.index.vectors @ qvec
        dense = _top_indices(sims, k_dense, mask)
        timings["dense"] = time.perf_counter() - t

        t = time.perf_counter()
        kw_scores = self.bm25.scores(query, mask)
        keyword = _top_indices(kw_scores, k_bm25, mask & (kw_scores > 0))
        timings["bm25"] = time.perf_counter() - t

        t = time.perf_counter()
        fused: dict[int, float] = defaultdict(float)
        found_by: dict[int, set] = defaultdict(set)
        for name, ranked in (("dense", dense), ("bm25", keyword)):
            for rank, idx in enumerate(ranked, start=1):
                fused[idx] += 1.0 / (rrf_k + rank)
                found_by[idx].add(name)
        ordered = sorted(fused, key=lambda i: (-fused[i], i))
        timings["fuse"] = time.perf_counter() - t

        t = time.perf_counter()
        groups: dict[str, dict] = {}
        for idx in ordered:
            chunk = self.index.chunks[idx]
            group = groups.setdefault(chunk["parent_id"], {
                "doc_id": chunk["doc_id"], "score": 0.0, "chunks": [], "found_by": set(),
                "dense": -1.0, "keyword": 0.0,
            })
            group["score"] += fused[idx]
            group["dense"] = max(group["dense"], float(sims[idx]))
            group["keyword"] = max(group["keyword"], float(kw_scores[idx]))
            group["chunks"].append(chunk)
            group["found_by"] |= found_by[idx]
        best_parents = sorted(groups.items(), key=lambda kv: -kv[1]["score"])[:top_n]

        results = []
        for parent_id, group in best_parents:
            parent = self._parent(group["doc_id"], parent_id)
            best_child = group["chunks"][0]
            results.append(Result(
                parent_id=parent_id, doc_id=parent["doc_id"], company=parent["company"],
                fiscal_year=parent["fiscal_year"], doc_type=parent["doc_type"],
                pdf_page=parent["pdf_page"], printed_page=parent.get("printed_page"),
                section=parent["section"], heading=parent["heading"], chunk_type=parent["chunk_type"],
                header=parent["header"], text=parent["text"], score=group["score"],
                matched_chunk_ids=[c["chunk_id"] for c in group["chunks"]],
                matched_text=best_child["text"], found_by=sorted(group["found_by"]),
                dense_score=group["dense"], keyword_score=group["keyword"],
            ))
        timings["parents"] = time.perf_counter() - t
        timings["total"] = time.perf_counter() - start
        return SearchOutput(results, timings)


def load_searcher(embedder_name: str | None = None, index_dir: Path = INDEX_DIR,
                  processed_dir: Path = PROCESSED_DIR) -> Searcher:
    embedder = get_embedder(embedder_name)
    return Searcher(load_index(embedder, index_dir), embedder, processed_dir)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_utf8(text: str) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(text)


def cmd_search(args: argparse.Namespace) -> int:
    searcher = load_searcher(args.embedder)
    year = args.year or infer_fiscal_years(args.query) or None
    filters = {"fiscal_year": year, "doc_type": args.doc_type, "company": args.company}
    out = searcher.search(args.query, top_n=args.top, **{k: v for k, v in filters.items() if v})
    if year and not args.year:
        print(f"(fiscal year filter taken from the question: {year})")
    if not out.results:
        print("No results.")
        return 1
    lines = []
    for rank, r in enumerate(out.results, start=1):
        snippet = " ".join(r.matched_text.split())[:200]
        label = r.section or r.heading or "-"
        lines.append(f"{rank}. {r.citation}  [{r.chunk_type}]  score {r.score:.4f}  via {'+'.join(r.found_by)}"
                     f"  section: {label}\n   {snippet}")
        if args.show_parent:
            lines.append("   " + "-" * 50 + "\n   " + r.text.replace("\n", "\n   "))
    t = out.timings
    lines.append(f"\ntimings (ms): embed {t['embed'] * 1000:.1f}  dense {t['dense'] * 1000:.1f}  "
                 f"bm25 {t['bm25'] * 1000:.1f}  fuse {t['fuse'] * 1000:.1f}  total {t['total'] * 1000:.1f}")
    _print_utf8("\n".join(lines))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Search the indexed reports")
    p.add_argument("query")
    p.add_argument("--year", type=int, help="fiscal year, e.g. 2026")
    p.add_argument("--doc-type", help="e.g. annual_report")
    p.add_argument("--company", help="e.g. HDFCBANK")
    p.add_argument("--top", type=int, default=5)
    p.add_argument("--show-parent", action="store_true", help="print the full parent text of each result")
    p.add_argument("--embedder", help="must match the model the index was built with")
    p.set_defaults(func=cmd_search)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
