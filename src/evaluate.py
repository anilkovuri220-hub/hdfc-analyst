"""
evaluate.py - the golden question set and its checks.

The golden set is a JSON-lines file (default eval/golden.jsonl), one question per line:

  id               unique, e.g. "G001"
  category         one of CATEGORIES
  question         what the user asks
  docs             doc_ids the question is about, e.g. ["HDFCBANK_FY2026_annual_report"]
  search_hints     phrases that help YOU find the answer pages (used by `suggest`)
  expected_answer  the correct answer, written by you after reading the PDF
  expected_pages   [{"doc_id": ..., "pdf_page": N}] pages that contain the evidence
  evidence_terms   words/numbers that must appear on those pages (checked automatically)
  must_abstain     true if the reports cannot answer it and the agent must say so
  verified         set to true ONLY after you checked the answer against the PDF
  notes            anything else

Usage (run from the project root, after parse.py):
    python src/evaluate.py check                 # validate the file and show what still needs you
    python src/evaluate.py suggest               # candidate pages for questions without pages yet
    python src/evaluate.py retrieval             # does search put the expected page in the top 5?
    python src/evaluate.py retrieval --k 3 --filter-docs --only-verified
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from parse import load_pages, search_pages
from search import infer_fiscal_years

GOLDEN_PATH = Path("eval/golden.jsonl")

CATEGORIES = {
    "numeric_lookup",    # one number from one place
    "trend_calc",        # a trend or calculation over years
    "definition_trap",   # basis, definition, merger, units
    "narrative",         # what management said and why
    "synthesis",         # needs several pages or years
    "locate_page",       # where is X discussed
    "abstain",           # the reports cannot answer it
    "out_of_scope",      # not a question about the documents (e.g. investment advice)
}
NO_EVIDENCE_CATEGORIES = {"abstain", "out_of_scope"}
REQUIRED_FIELDS = (
    "id", "category", "question", "docs", "search_hints", "expected_answer",
    "expected_pages", "evidence_terms", "must_abstain", "verified", "notes",
)


# --------------------------------------------------------------------------- #
# Loading and checking
# --------------------------------------------------------------------------- #
def load_golden(path: Path = GOLDEN_PATH) -> tuple[list[dict], list[str]]:
    """Return (rows, errors). Bad JSON lines are reported with their line number."""
    rows, errors = [], []
    if not path.exists():
        return [], [f"{path} not found"]
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(f"line {number}: not valid JSON ({exc.msg})")
    return rows, errors


def _flat(text: str) -> str:
    return " ".join(text.split()).lower()


def _page_text(doc_id: str, pdf_page: int, cache: dict) -> str | None:
    """Lower-cased text of one parsed page, or None if the document is not parsed."""
    if doc_id not in cache:
        try:
            cache[doc_id] = {r["pdf_page"]: _flat(r["text"]) for r in load_pages(doc_id)}
        except FileNotFoundError:
            cache[doc_id] = None
    pages = cache[doc_id]
    return None if pages is None else pages.get(pdf_page, "")


def check_rows(rows: list[dict]) -> tuple[list[str], list[str]]:
    """Return (errors, todo). Errors are mistakes; todo is work still waiting for you."""
    errors: list[str] = []
    todo: list[str] = []
    seen_ids: set[str] = set()
    cache: dict = {}

    for index, row in enumerate(rows, start=1):
        rid = row.get("id", f"row {index}")
        missing = [f for f in REQUIRED_FIELDS if f not in row]
        if missing:
            errors.append(f"{rid}: missing fields {missing}")
            continue
        if rid in seen_ids:
            errors.append(f"{rid}: duplicate id")
        seen_ids.add(rid)
        if row["category"] not in CATEGORIES:
            errors.append(f"{rid}: unknown category {row['category']!r}")
        if not str(row["question"]).strip():
            errors.append(f"{rid}: empty question")

        no_evidence = row["category"] in NO_EVIDENCE_CATEGORIES
        if no_evidence:
            if row["expected_pages"]:
                errors.append(f"{rid}: {row['category']} questions must not list expected pages")
            if row["category"] == "abstain" and not row["must_abstain"]:
                errors.append(f"{rid}: abstain questions need must_abstain = true")
            continue
        if row["must_abstain"]:
            errors.append(f"{rid}: must_abstain is true but category is {row['category']!r}")

        if not str(row["expected_answer"]).strip():
            todo.append(f"{rid}: write the expected answer")
        if not row["expected_pages"]:
            todo.append(f"{rid}: add expected pages (try: suggest)")
            continue

        page_texts = []
        unparsed: set[str] = set()
        for ref in row["expected_pages"]:
            text = _page_text(ref.get("doc_id", ""), ref.get("pdf_page", -1), cache)
            if text is None:
                if ref.get("doc_id") not in unparsed:           # say it once per document
                    unparsed.add(ref.get("doc_id"))
                    todo.append(f"{rid}: {ref.get('doc_id')} is not parsed yet, so pages could not be checked")
            elif text == "":
                errors.append(f"{rid}: {ref['doc_id']} has no page {ref['pdf_page']}")
            else:
                page_texts.append(text)
        if page_texts:
            combined = " ".join(page_texts)
            for term in row["evidence_terms"]:
                if _flat(term) not in combined:
                    errors.append(f"{rid}: evidence term {term!r} not found on the expected pages")
        if row["verified"] and not row["evidence_terms"]:
            errors.append(f"{rid}: verified rows need at least one evidence term")
    return errors, todo


# --------------------------------------------------------------------------- #
# Commands
# --------------------------------------------------------------------------- #
def _print_utf8(text: str) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(text)


def cmd_check(args: argparse.Namespace) -> int:
    rows, load_errors = load_golden(Path(args.file))
    errors, todo = check_rows(rows)
    errors = load_errors + errors

    by_category = Counter(r.get("category", "?") for r in rows)
    verified = sum(1 for r in rows if r.get("verified") is True)
    lines = [f"{len(rows)} questions in {args.file}; {verified} verified by you"]
    lines += [f"  {n:>3}  {cat}" for cat, n in sorted(by_category.items())]
    if errors:
        lines.append(f"\n{len(errors)} ERROR(S):")
        lines += [f"  - {e}" for e in errors]
    if todo:
        lines.append(f"\n{len(todo)} item(s) waiting for you:")
        lines += [f"  - {t}" for t in todo[: args.max_todo]]
        if len(todo) > args.max_todo:
            lines.append(f"  ... and {len(todo) - args.max_todo} more (use --max-todo)")
    if not errors and not todo:
        lines.append("\nAll checks passed.")
    _print_utf8("\n".join(lines))
    return 1 if errors else 0


def cmd_suggest(args: argparse.Namespace) -> int:
    rows, load_errors = load_golden(Path(args.file))
    if load_errors:
        _print_utf8("\n".join(load_errors))
        return 1
    shown = 0
    for row in rows:
        if row.get("category") in NO_EVIDENCE_CATEGORIES or row.get("expected_pages"):
            continue
        if not row.get("search_hints") or not row.get("docs"):
            continue
        lines = [f"\n{row['id']} [{row['category']}] {row['question']}"]
        for doc_id in row["docs"]:
            try:
                hits = search_pages(doc_id, row["search_hints"])
            except FileNotFoundError:
                lines.append(f"  {doc_id}: not parsed yet")
                continue
            lines.append(f"  {doc_id}: " + ("no matches" if not hits else f"{len(hits)} matching page(s)"))
            for count, page, snippet in hits[: args.top]:
                lines.append(f"    pdf_page {page:>4}  x{count}  ...{snippet}...")
        _print_utf8("\n".join(lines))
        shown += 1
    if not shown:
        print("Nothing to suggest: every question already has pages (or has no search hints).")
    return 0


# --------------------------------------------------------------------------- #
# Retrieval scoring (does search find the expected page?)
# --------------------------------------------------------------------------- #
def expected_set(row: dict) -> set[tuple[str, int]]:
    return {(ref["doc_id"], ref["pdf_page"]) for ref in row["expected_pages"]}


def rank_of_first_hit(results, expected: set[tuple[str, int]]) -> int | None:
    """1-based rank of the first result on an expected page, or None."""
    for rank, result in enumerate(results, start=1):
        if (result.doc_id, result.pdf_page) in expected:
            return rank
    return None


def run_retrieval(rows: list[dict], searcher, k: int = 5, filter_docs: bool = False,
                  only_verified: bool = False, infer_year: bool = True) -> list[dict]:
    """Search every question that has expected pages and record where the evidence ranked."""
    scored = []
    for row in rows:
        if row.get("category") in NO_EVIDENCE_CATEGORIES or not row.get("expected_pages"):
            continue
        if only_verified and not row.get("verified"):
            continue
        filters: dict = {}
        if filter_docs and row.get("docs"):
            filters = {"doc_id": row["docs"]}                       # oracle: the question's own documents
        elif infer_year and infer_fiscal_years(row["question"]):
            filters = {"fiscal_year": infer_fiscal_years(row["question"])}   # what the real app does
        output = searcher.search(row["question"], top_n=k, **filters)
        expected = expected_set(row)
        found = {(r.doc_id, r.pdf_page) for r in output.results} & expected
        scored.append({
            "id": row["id"], "category": row["category"], "verified": bool(row.get("verified")),
            "rank": rank_of_first_hit(output.results, expected),
            "found": len(found), "expected": len(expected),
            "ms": output.timings["total"] * 1000,
            "top": [r.citation for r in output.results],
        })
    return scored


def summarize_retrieval(scored: list[dict]) -> dict:
    """Hit rate and mean reciprocal rank, overall and per category."""
    def stats(items: list[dict]) -> dict:
        n = len(items)
        hits = sum(1 for i in items if i["rank"] is not None)
        mrr = sum(1 / i["rank"] for i in items if i["rank"]) / n if n else 0.0
        return {"n": n, "hits": hits, "hit_rate": hits / n if n else 0.0, "mrr": mrr}

    by_category: dict[str, list[dict]] = {}
    for item in scored:
        by_category.setdefault(item["category"], []).append(item)
    return {"overall": stats(scored), "by_category": {c: stats(v) for c, v in sorted(by_category.items())}}


def cmd_retrieval(args: argparse.Namespace) -> int:
    from search import load_searcher            # imported here so `check` works without an index

    rows, load_errors = load_golden(Path(args.file))
    if load_errors:
        _print_utf8("\n".join(load_errors))
        return 1
    scored = run_retrieval(rows, load_searcher(args.embedder), k=args.k, filter_docs=args.filter_docs,
                           only_verified=args.only_verified, infer_year=not args.no_infer_year)
    if not scored:
        print("No questions with expected pages to score. Fill in expected_pages (see: suggest) "
              "or drop --only-verified.")
        return 1

    lines = []
    for item in scored:
        mark = "HIT " if item["rank"] else "MISS"
        where = f"rank {item['rank']}" if item["rank"] else f"not in top {args.k}"
        lines.append(f"{item['id']} {mark} {where:<14} found {item['found']}/{item['expected']} expected page(s)  "
                     f"{item['ms']:.0f} ms  [{item['category']}]" + ("" if item["verified"] else "  (unverified)"))
        if not item["rank"]:
            lines.append(f"       got: {', '.join(item['top']) or 'nothing'}")
    summary = summarize_retrieval(scored)
    o = summary["overall"]
    lines.append(f"\nOverall: {o['hits']}/{o['n']} questions have an expected page in the top {args.k} "
                 f"(hit rate {o['hit_rate']:.0%}), mean reciprocal rank {o['mrr']:.2f}")
    for category, st in summary["by_category"].items():
        lines.append(f"  {category:<16} {st['hits']}/{st['n']}  MRR {st['mrr']:.2f}")
    unverified = sum(1 for i in scored if not i["verified"])
    if unverified:
        lines.append(f"\n{unverified} of these questions are not verified yet, so treat the score as provisional.")
    _print_utf8("\n".join(lines))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Golden question set tools")
    sub = p.add_subparsers(dest="command", required=True)

    sc = sub.add_parser("check", help="validate the golden file")
    sc.add_argument("--file", default=str(GOLDEN_PATH))
    sc.add_argument("--max-todo", type=int, default=40)
    sc.set_defaults(func=cmd_check)

    sr = sub.add_parser("retrieval", help="score search against the expected pages")
    sr.add_argument("--file", default=str(GOLDEN_PATH))
    sr.add_argument("--k", type=int, default=5, help="how many results count")
    sr.add_argument("--filter-docs", action="store_true", help="restrict each search to the question's own documents")
    sr.add_argument("--only-verified", action="store_true")
    sr.add_argument("--no-infer-year", action="store_true", help="do not turn years in the question into a filter")
    sr.add_argument("--embedder", help="must match the model the index was built with")
    sr.set_defaults(func=cmd_retrieval)

    ss = sub.add_parser("suggest", help="candidate pages for questions that have none")
    ss.add_argument("--file", default=str(GOLDEN_PATH))
    ss.add_argument("--top", type=int, default=5)
    ss.set_defaults(func=cmd_suggest)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
