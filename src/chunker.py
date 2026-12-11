"""
chunker.py - turn parsed pages into parent/child chunks for retrieval.

Design choices (and why):
  * Chunks never cross a page. Every chunk therefore has exactly one PDF page,
    so a citation like "p.247" is always exact and checkable.
  * Child chunks (~500 chars) are what we embed and search: small pieces match
    a question precisely. Parent chunks (~2000 chars) are what the LLM reads:
    more context around the match. Children store only a parent_id, not the
    parent text (the old design copied the parent into every child).
  * Every chunk carries a context header, e.g.
        HDFC Bank | FY2026 Annual Report | Financial Statements | p.247
    so a passage never loses track of where it came from.
  * Section labels come from the running headers that parse.py removed
    (a header on nearly every page is document-level and ignored; one that
    appears on only some pages is a section label) plus headings detected on
    the page, carried forward until a new heading appears.
  * Numbers are never altered: chunking only splits at line boundaries (or
    sentence/word boundaries for a single very long line).

Usage (run from the project root, after parse.py):
    python src/chunker.py chunk                          # all parsed documents
    python src/chunker.py chunk HDFCBANK_FY2026_annual_report
    python src/chunker.py stats HDFCBANK_FY2026_annual_report
    python src/chunker.py show  HDFCBANK_FY2026_annual_report:p0247:P0:c1
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, namedtuple
from dataclasses import dataclass, replace
from pathlib import Path

from parse import NUMERIC_ONLY_RE, PROCESSED_DIR, _norm_line, load_pages, read_registry

COMPANY_NAMES = {"HDFCBANK": "HDFC Bank", "ICICIBANK": "ICICI Bank"}
DOC_TYPE_LABELS = {
    "annual_report": "Annual Report",
    "earnings_call": "Earnings Call",
    "pillar3": "Pillar 3 Disclosures",
}
MERGE_SLACK = 1.2        # a tiny tail chunk may be merged into its neighbour up to 20% over the limit


@dataclass(frozen=True)
class ChunkConfig:
    parent_max: int = 2200
    parent_soft: int = 1500        # after this size, prefer to close a parent at the end of a sentence
    parent_min: int = 300
    child_max: int = 500
    child_soft: int = 380
    child_min: int = 120
    heading_split_min: int = 300   # start a new parent at a heading once the current one has this much text
    table_digit_ratio: float = 0.30
    doc_level_start_frac: float = 0.20   # a header seen from the first 20% ...
    doc_level_end_frac: float = 0.80     # ... to the last 20% of the document is document-level
    label_carry_pages: int = 2           # a page with no label inherits one from at most this many pages back
    skip_low_text: bool = True


Atom = namedtuple("Atom", "text heading is_heading")


# --------------------------------------------------------------------------- #
# Splitting primitives
# --------------------------------------------------------------------------- #
def ends_sentence(text: str) -> bool:
    return text.rstrip().endswith((".", "!", "?", ":"))


def split_long(text: str, max_chars: int) -> list[str]:
    """Split one over-long line at sentence ends, then at spaces. Never alters words."""
    if len(text) <= max_chars:
        return [text]
    out: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+", text):
        while len(piece) > max_chars:
            cut = piece.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            out.append(piece[:cut].rstrip())
            piece = piece[cut:].lstrip()
        if piece:
            out.append(piece)
    return out


def _size(group: list[Atom]) -> int:
    return sum(len(a.text) for a in group) + max(len(group) - 1, 0)


def pack_atoms(
    atoms: list[Atom],
    max_chars: int,
    soft_chars: int | None = None,
    heading_split_min: int | None = None,
    min_chars: int = 0,
) -> list[list[Atom]]:
    """Greedily pack lines into groups no larger than max_chars.

    A group is closed early (a) at the end of a sentence once it passes soft_chars,
    or (b) just before a heading once it holds heading_split_min characters.
    A tiny last group is merged into the one before it."""
    groups: list[list[Atom]] = []
    cur: list[Atom] = []
    size = 0
    for atom in atoms:
        add = len(atom.text) + (1 if cur else 0)
        if cur:
            close = (
                size + add > max_chars
                or (soft_chars is not None and size >= soft_chars and ends_sentence(cur[-1].text))
                or (heading_split_min is not None and atom.is_heading and size >= heading_split_min)
            )
            if close:
                groups.append(cur)
                cur, size, add = [], 0, len(atom.text)
        cur.append(atom)
        size += add
    if cur:
        groups.append(cur)
    if len(groups) >= 2 and _size(groups[-1]) < min_chars and \
            _size(groups[-2]) + 1 + _size(groups[-1]) <= max_chars * MERGE_SLACK:
        groups[-2].extend(groups.pop())
    return groups


def digit_ratio(text: str) -> float:
    non_space = sum(1 for c in text if not c.isspace())
    return sum(c.isdigit() for c in text) / non_space if non_space else 0.0


# --------------------------------------------------------------------------- #
# Context: section labels and headers
# --------------------------------------------------------------------------- #
def section_labels(pages: list[dict], cfg: ChunkConfig) -> dict[int, str]:
    """pdf_page -> section label built from running headers that are NOT document-level.

    A removed header line is document-level (company name, report title) when it is
    seen from near the start to near the end of the document. That holds even when it
    sits only on odd or only on even pages. A section tab covers just part of the
    document. Page numbers are ignored. A page with no label of its own inherits the
    last one for up to cfg.label_carry_pages pages (alternating left/right layouts)."""
    per_page: dict[int, list[tuple[str, str]]] = {}
    seen_on: dict[str, list[int]] = {}
    for page in pages:
        labels = []
        for line in page.get("removed_lines", []):
            norm = _norm_line(line)
            if norm and not NUMERIC_ONLY_RE.match(norm):
                labels.append((norm, line.strip()))
                seen_on.setdefault(norm, []).append(page["pdf_page"])
        per_page[page["pdf_page"]] = labels
    if not per_page:
        return {}

    first, last = min(per_page), max(per_page)
    span = max(last - first, 1)

    def is_document_level(norm: str) -> bool:
        pages_seen = seen_on[norm]
        return ((min(pages_seen) - first) / span <= cfg.doc_level_start_frac
                and (max(pages_seen) - first) / span >= cfg.doc_level_end_frac)

    result: dict[int, str] = {}
    last_label, last_label_page = "", None
    for pdf_page in sorted(per_page):
        own = " ".join(line for norm, line in per_page[pdf_page] if not is_document_level(norm))
        if own:
            last_label, last_label_page = own, pdf_page
            result[pdf_page] = own
        elif last_label_page is not None and pdf_page - last_label_page <= cfg.label_carry_pages:
            result[pdf_page] = last_label
        else:
            result[pdf_page] = ""
    return result


def make_header(page: dict, section: str, heading: str) -> str:
    company = COMPANY_NAMES.get(page["company"], page["company"])
    year = f"FY{page['fiscal_year']}" if page.get("fiscal_year") else ""
    doc_label = DOC_TYPE_LABELS.get(page["doc_type"], page["doc_type"])
    parts = [company, f"{year} {doc_label}".strip(), section, heading, f"p.{page['pdf_page']}"]
    return " | ".join(p for p in parts if p)


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
def page_atoms(page: dict, carried_heading: str, cfg: ChunkConfig) -> tuple[list[Atom], str]:
    heads = set(page.get("headings") or [])
    current = carried_heading
    atoms: list[Atom] = []
    for raw in page["text"].splitlines():
        line = raw.strip()
        if not line:
            continue
        is_head = line in heads
        if is_head:
            current = line
        # split at the smallest limit so no single atom can exceed a child (or a parent)
        atoms.extend(Atom(piece, current, is_head) for piece in split_long(line, cfg.child_max))
    return atoms, current


def chunk_document(
    pages: list[dict], cfg: ChunkConfig = ChunkConfig()
) -> tuple[list[dict], list[dict]]:
    """Return (parents, children) for one document's page records."""
    sections = section_labels(pages, cfg)
    parents: list[dict] = []
    children: list[dict] = []
    heading = ""

    for page in pages:
        atoms, heading = page_atoms(page, heading, cfg)
        if (cfg.skip_low_text and page.get("low_text")) or not atoms:
            continue
        section = sections.get(page["pdf_page"], "")
        base = {
            "doc_id": page["doc_id"],
            "company": page["company"],
            "fiscal_year": page["fiscal_year"],
            "doc_type": page["doc_type"],
            "pdf_page": page["pdf_page"],
            "printed_page": page.get("printed_page"),
            "section": section,
        }
        parent_groups = pack_atoms(
            atoms, cfg.parent_max, cfg.parent_soft, cfg.heading_split_min, cfg.parent_min
        )
        for k, p_group in enumerate(parent_groups):
            parent_id = f"{page['doc_id']}:p{page['pdf_page']:04d}:P{k}"
            p_text = "\n".join(a.text for a in p_group)
            p_heading = p_group[0].heading
            parents.append({
                **base,
                "parent_id": parent_id,
                "heading": p_heading,
                "chunk_type": "table" if digit_ratio(p_text) >= cfg.table_digit_ratio else "text",
                "header": make_header(page, section, p_heading),
                "text": p_text,
                "n_chars": len(p_text),
            })
            child_groups = pack_atoms(p_group, cfg.child_max, cfg.child_soft, None, cfg.child_min)
            for j, c_group in enumerate(child_groups):
                c_text = "\n".join(a.text for a in c_group)
                c_heading = c_group[0].heading
                header = make_header(page, section, c_heading)
                children.append({
                    **base,
                    "chunk_id": f"{parent_id}:c{j}",
                    "parent_id": parent_id,
                    "heading": c_heading,
                    "chunk_type": "table" if digit_ratio(c_text) >= cfg.table_digit_ratio else "text",
                    "text": c_text,
                    "embed_text": f"{header}\n{c_text}",
                    "n_chars": len(c_text),
                })
    return parents, children


# --------------------------------------------------------------------------- #
# Storage
# --------------------------------------------------------------------------- #
def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_chunks(doc_id: str, parents: list[dict], children: list[dict],
                 out_dir: Path = PROCESSED_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    parents_path = out_dir / f"{doc_id}.parents.jsonl"
    children_path = out_dir / f"{doc_id}.children.jsonl"
    _write_jsonl(parents_path, parents)
    _write_jsonl(children_path, children)
    return parents_path, children_path


def load_children(doc_id: str, processed_dir: Path = PROCESSED_DIR) -> list[dict]:
    path = processed_dir / f"{doc_id}.children.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/chunker.py chunk {doc_id}")
    return _read_jsonl(path)


def load_parents(doc_id: str, processed_dir: Path = PROCESSED_DIR) -> dict[str, dict]:
    """parent_id -> parent record (used to fetch the text the LLM reads)."""
    path = processed_dir / f"{doc_id}.parents.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/chunker.py chunk {doc_id}")
    return {row["parent_id"]: row for row in _read_jsonl(path)}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _print_utf8(text: str) -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(text)


def _config_from_args(args: argparse.Namespace) -> ChunkConfig:
    cfg = ChunkConfig()
    if getattr(args, "parent_max", None):
        cfg = replace(cfg, parent_max=args.parent_max, parent_soft=int(args.parent_max * 0.7))
    if getattr(args, "child_max", None):
        cfg = replace(cfg, child_max=args.child_max, child_soft=int(args.child_max * 0.76))
    return cfg


def _summary_line(doc_id: str, pages: int, parents: list[dict], children: list[dict]) -> str:
    avg = sum(c["n_chars"] for c in children) / len(children) if children else 0
    tables = sum(1 for c in children if c["chunk_type"] == "table")
    share = 100 * tables / len(children) if children else 0
    return (f"{doc_id}: {pages} pages -> {len(parents)} parents, {len(children)} children "
            f"(avg {avg:.0f} chars, {share:.0f}% numeric/table-like)")


def cmd_chunk(args: argparse.Namespace) -> int:
    doc_ids = args.doc_ids or sorted(read_registry())
    if not doc_ids:
        print("No parsed documents found. Run: python src/parse.py parse data/raw")
        return 1
    cfg = _config_from_args(args)
    for doc_id in doc_ids:
        pages = list(load_pages(doc_id))
        parents, children = chunk_document(pages, cfg)
        write_chunks(doc_id, parents, children)
        print(_summary_line(doc_id, len(pages), parents, children))
        biggest = max((c["n_chars"] for c in children), default=0)
        print(f"  largest child: {biggest} chars; section labels seen: "
              f"{len({c['section'] for c in children if c['section']})}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    children = load_children(args.doc_id)
    parents = load_parents(args.doc_id)
    sizes = sorted(c["n_chars"] for c in children)
    if not sizes:
        print("No chunks.")
        return 1
    sections = Counter(c["section"] or "(none)" for c in children)
    lines = [
        f"{args.doc_id}: {len(parents)} parents, {len(children)} children",
        f"  child size  min {sizes[0]}  median {sizes[len(sizes) // 2]}  max {sizes[-1]}",
        f"  pages covered: {len({c['pdf_page'] for c in children})}",
        "  chunks per section label:",
    ]
    lines += [f"    {n:>5}  {label}" for label, n in sections.most_common(10)]
    _print_utf8("\n".join(lines))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    doc_id = args.chunk_id.split(":", 1)[0]
    parents = load_parents(doc_id)
    for child in load_children(doc_id):
        if child["chunk_id"] == args.chunk_id:
            parent = parents[child["parent_id"]]
            _print_utf8(
                f"CHILD  {child['chunk_id']}  [{child['chunk_type']}]\n{child['embed_text']}\n"
                f"{'-' * 60}\nPARENT {parent['parent_id']}  ({parent['n_chars']} chars)\n"
                f"{parent['header']}\n{parent['text']}"
            )
            return 0
    print(f"Chunk {args.chunk_id} not found")
    return 1


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parent/child chunking of parsed pages")
    sub = p.add_subparsers(dest="command", required=True)

    sc = sub.add_parser("chunk", help="chunk parsed documents (all, or the ones named)")
    sc.add_argument("doc_ids", nargs="*")
    sc.add_argument("--parent-max", type=int)
    sc.add_argument("--child-max", type=int)
    sc.set_defaults(func=cmd_chunk)

    ss = sub.add_parser("stats", help="size and section statistics for a chunked document")
    ss.add_argument("doc_id")
    ss.set_defaults(func=cmd_stats)

    sh = sub.add_parser("show", help="print one child chunk with its parent")
    sh.add_argument("chunk_id")
    sh.set_defaults(func=cmd_show)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
