"""
parse.py - page-accurate PDF parsing for the HDFC Bank analyst agent.

Why page accuracy matters: every number and quote the agent shows must cite a
page the user can open and check. So this module keeps the PDF page number
with every piece of text, strips repeated headers/footers, and flags pages
that need attention (scanned pages, likely tables).

Usage (run from the project root):
    python src/parse.py parse data/raw                 # parse every PDF in a folder
    python src/parse.py parse data/raw/HDFCBANK_FY2026_annual_report.pdf
    python src/parse.py parse data/raw --tables        # also count tables per page (slower)
    python src/parse.py show HDFCBANK_FY2026_annual_report 45
    python src/parse.py find HDFCBANK_FY2026_annual_report "net interest margin" NIM
    python src/parse.py units HDFCBANK_FY2026_annual_report   # check currency symbols
    python src/parse.py removed HDFCBANK_FY2026_annual_report # audit stripped headers/footers
    python src/parse.py lowtext HDFCBANK_FY2026_annual_report # pages with almost no text

File naming convention (the name carries the metadata):
    <COMPANY>_FY<YYYY>[_<doc_type>].pdf
    e.g. HDFCBANK_FY2026_annual_report.pdf   (doc_type defaults to annual_report)
FY2026 means the year ended 31 March 2026.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import pymupdf  # PyMuPDF

PROCESSED_DIR = Path("data/processed")
REGISTRY_PATH = Path("data/registry.csv")
REGISTRY_FIELDS = [
    "doc_id", "company", "fiscal_year", "doc_type", "file",
    "sha256", "pages", "low_text_pages", "parsed_at",
]

NAME_RE = re.compile(
    r"^(?P<company>[A-Za-z0-9]+)_FY(?P<fy>\d{4})(?:_(?P<doc_type>[A-Za-z0-9_]+))?$"
)

LOW_TEXT_CHARS = 50          # pages with fewer characters are flagged
BOILERPLATE_SHARE = 0.30     # a header/footer line must appear on >=30% of pages
MIN_PAGES_FOR_BOILERPLATE = 5
ZONE_LINES = 3               # look at the first/last 3 non-empty lines of a page


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_filename(stem: str) -> dict:
    """Pull company / fiscal year / doc type out of a file name."""
    m = NAME_RE.match(stem)
    if not m:
        return {"company": "UNKNOWN", "fiscal_year": None, "doc_type": "unknown"}
    return {
        "company": m.group("company").upper(),
        "fiscal_year": int(m.group("fy")),
        "doc_type": (m.group("doc_type") or "annual_report").lower(),
    }


_RUPEE_H_RE = re.compile(r"(?<!\w)H (?=\d)")
_NOT_CURRENCY_BEFORE_H = {
    "annexure", "schedule", "table", "note", "section", "part", "appendix",
    "form", "figure", "exhibit", "item", "tier", "clause",
}


def _fix_rupee_h(match: "re.Match[str]") -> str:
    words = match.string[: match.start()].split()
    previous = words[-1].lower().strip(":.,()") if words else ""
    return match.group(0) if previous in _NOT_CURRENCY_BEFORE_H else "\u20b9 "


AMOUNT_PREFIX_RE = re.compile(
    r"(?P<prefix>[^\s\d]{1,3})\s?\d[\d,]*(?:\.\d+)?\s*(?:crore|lakh|million|billion)\b",
    re.IGNORECASE,
)


def amount_prefixes(texts: list[str]) -> Counter:
    """Count the symbols that sit right before amounts like '... 1,234 crore'.
    Anything other than the rupee sign is a currency encoding we may still need to fix."""
    counts: Counter = Counter()
    for text in texts:
        for m in AMOUNT_PREFIX_RE.finditer(text):
            counts[m.group("prefix")] += 1
    return counts


_SUPERSCRIPT_DIGITS = "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079"
_SUPERSCRIPT_RUN_RE = re.compile(f"[{_SUPERSCRIPT_DIGITS}]+")
_SUPERSCRIPT_TO_ASCII = str.maketrans(_SUPERSCRIPT_DIGITS, "0123456789")


def _protect_superscripts(text: str) -> str:
    """Turn footnote markers like '3.34\u00b9' into '3.34[^1]'.

    Without this, Unicode normalisation would turn the superscript into a plain
    digit and silently change the number (3.34 -> 3.341)."""
    return _SUPERSCRIPT_RUN_RE.sub(
        lambda m: "[^" + m.group(0).translate(_SUPERSCRIPT_TO_ASCII) + "]", text
    )


def normalize_text(text: str) -> str:
    """Light cleanup: unify ligatures/odd spaces, trim lines, collapse blank runs."""
    text = _protect_superscripts(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00a0", " ")
    # Many Indian annual reports encode the rupee sign so it extracts as a backtick.
    # Only convert a backtick that sits directly before a number.
    text = re.sub(r"`\s*(?=\d)", "\u20b9 ", text)
    # Some pages use a different font where the rupee sign extracts as a capital H
    # followed by a space and a number (e.g. "H 31,05,250.5 crore"). 'H1' and labels
    # like "Annexure H 2" are left alone.
    text = _RUPEE_H_RE.sub(_fix_rupee_h, text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    text = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _norm_line(line: str) -> str:
    """Normalise a line so 'Page 12' and 'Page 13' look identical."""
    return re.sub(r"\s+", " ", re.sub(r"\d+", "#", line.lower())).strip()


def extract_headings(page: "pymupdf.Page", max_headings: int = 3) -> list[str]:
    """Heading *candidates*: short lines set in a clearly larger font than the body."""
    try:
        blocks = page.get_text("dict")["blocks"]
    except Exception:
        return []

    sizes: Counter = Counter()
    lines: list[tuple[float, str]] = []
    for block in blocks:
        for line in block.get("lines", []):
            spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
            if not spans:
                continue
            text = " ".join(s["text"].strip() for s in spans).strip()
            size = max(s["size"] for s in spans)
            for s in spans:
                sizes[round(s["size"], 1)] += len(s["text"])
            lines.append((size, text))

    if not sizes:
        return []
    body_size = sizes.most_common(1)[0][0]

    candidates = []
    for size, text in lines:
        if size >= body_size * 1.25 and 3 <= len(text) <= 100 and not text.isdigit():
            candidates.append((size, text))
    # keep reading order, biggest first only for selection
    biggest = sorted(candidates, key=lambda c: -c[0])[:max_headings]
    keep = {t for _, t in biggest}
    seen, ordered = set(), []
    for _, t in candidates:
        if t in keep and t not in seen:
            ordered.append(t)
            seen.add(t)
    return ordered


# --------------------------------------------------------------------------- #
# Header / footer removal
# --------------------------------------------------------------------------- #
def _zone_indices(lines: list[str]) -> list[int]:
    nonempty = [i for i, ln in enumerate(lines) if ln.strip()]
    return sorted(set(nonempty[:ZONE_LINES] + nonempty[-ZONE_LINES:]))


def find_boilerplate(pages_lines: list[list[str]]) -> set[str]:
    """Normalised lines that repeat in the top/bottom zone of many pages."""
    n_pages = len(pages_lines)
    if n_pages < MIN_PAGES_FOR_BOILERPLATE:
        return set()
    counts: Counter = Counter()
    for lines in pages_lines:
        seen = {_norm_line(lines[i]) for i in _zone_indices(lines)}
        counts.update(s for s in seen if s and len(s) < 120)
    return {s for s, c in counts.items() if c / n_pages >= BOILERPLATE_SHARE}


# A normalised line made only of '#' and separators (e.g. "#", "# # #", "#-#").
NUMERIC_ONLY_RE = re.compile(r"^[#\s|/\-\u2013.:]*$")


def find_page_number_offset(pages_lines: list[list[str]]) -> int | None:
    """Work out how the printed page numbers relate to PDF page numbers.

    If footers read 11, 12, 13 ... on pdf pages 1, 2, 3 ... the offset is 10.
    Returns None unless the same offset holds on a large share of pages, so a
    random lone number in a table can never be mistaken for a page number."""
    n_pages = len(pages_lines)
    if n_pages < MIN_PAGES_FOR_BOILERPLATE:
        return None
    counts: Counter = Counter()
    for pdf_page, lines in enumerate(pages_lines, start=1):
        offsets = set()
        for i in _zone_indices(lines):
            token = lines[i].strip()
            if token.isdigit() and len(token) <= 4:
                offsets.add(int(token) - pdf_page)
        counts.update(offsets)
    if not counts:
        return None
    offset, support = counts.most_common(1)[0]
    return offset if support / n_pages >= BOILERPLATE_SHARE else None


def strip_boilerplate(
    lines: list[str],
    boiler: set[str],
    pdf_page: int = 0,
    page_offset: int | None = None,
) -> tuple[list[str], str | None, list[str]]:
    """Remove running headers/footers from the top/bottom zone of one page.

    Returns (kept_lines, printed_page_number, removed_lines).
    Lines made only of numbers are removed ONLY when they equal the expected page
    number (pdf_page + page_offset). Any other numeric line is real content
    (a table value, a year) and is kept."""
    drop: set[int] = set()
    printed_page = None
    removed: list[str] = []
    for i in _zone_indices(lines):
        norm = _norm_line(lines[i])
        if norm not in boiler:
            continue
        token = lines[i].strip()
        if NUMERIC_ONLY_RE.match(norm):
            is_page_number = (
                token.isdigit() and len(token) <= 4
                and page_offset is not None and int(token) == pdf_page + page_offset
            )
            if not is_page_number:
                continue
            printed_page = token
        drop.add(i)
        removed.append(token)
    return [ln for i, ln in enumerate(lines) if i not in drop], printed_page, removed


# --------------------------------------------------------------------------- #
# Core parsing
# --------------------------------------------------------------------------- #
def parse_pdf(
    pdf_path: Path,
    detect_tables: bool = False,
    sort_blocks: bool = False,
) -> tuple[list[dict], dict]:
    """
    Parse one PDF into one record per page.

    sort_blocks=False keeps the PDF's own reading order (usually right for
    multi-column annual reports). Use True only if text comes out scrambled.
    Returns (records, summary).
    """
    meta = parse_filename(pdf_path.stem)
    doc_id = pdf_path.stem

    with pymupdf.open(pdf_path) as doc:
        raw_pages: list[tuple[int, str, str, list[str], int | None]] = []
        for index, page in enumerate(doc):
            try:
                text = page.get_text("text", sort=sort_blocks)
            except Exception as exc:  # keep going, but make the failure visible
                text = ""
                print(f"  ! page {index + 1}: text extraction failed ({exc})")
            try:
                label = page.get_label() or ""
            except Exception:
                label = ""
            headings = extract_headings(page)
            n_tables = None
            if detect_tables:
                try:
                    n_tables = len(page.find_tables().tables)
                except Exception:
                    n_tables = None
            raw_pages.append((index + 1, label, text, headings, n_tables))

    pages_lines = [normalize_text(t).splitlines() for _, _, t, _, _ in raw_pages]
    boiler = find_boilerplate(pages_lines)
    page_offset = find_page_number_offset(pages_lines)

    records: list[dict] = []
    removed_patterns: set[str] = set()
    for (pdf_page, label, _t, headings, n_tables), lines in zip(raw_pages, pages_lines):
        kept, printed_page, removed = strip_boilerplate(lines, boiler, pdf_page, page_offset)
        removed_patterns.update(_norm_line(r) for r in removed)
        text = normalize_text("\n".join(kept))
        record = {
            "doc_id": doc_id,
            "company": meta["company"],
            "fiscal_year": meta["fiscal_year"],
            "doc_type": meta["doc_type"],
            "pdf_page": pdf_page,            # page number in a PDF viewer (use for citations)
            "page_label": label,             # label defined inside the PDF, if any
            "printed_page": printed_page,    # number printed on the page, if detected
            "headings": headings,
            "removed_lines": removed,        # header/footer lines taken out (also hints at the section)
            "n_chars": len(text),
            "low_text": len(text) < LOW_TEXT_CHARS,
            "text": text,
        }
        if detect_tables:
            record["n_tables"] = n_tables
        records.append(record)

    low = sum(1 for r in records if r["low_text"])
    summary = {
        "doc_id": doc_id,
        "pages": len(records),
        "low_text_pages": low,
        "boilerplate_patterns": sorted(removed_patterns),
        "page_number_offset": page_offset,
        "year_check": check_fiscal_year(records, meta["fiscal_year"], meta["doc_type"]),
        "possibly_scanned": bool(records) and low / len(records) > 0.20,
        **meta,
    }
    return records, summary



YEAR_LABEL_RE = re.compile(r"(?<!\d)(20\d{2})\s*[-\u2013]\s*(?:20)?(\d{2})(?!\d)")


def expected_year_label(fiscal_year: int) -> str:
    """FY2026 (year ended 31 March 2026) is written '2025-26' in Indian annual reports."""
    return f"{fiscal_year - 1}-{str(fiscal_year)[-2:]}"


def check_fiscal_year(records: list[dict], fiscal_year: int | None, doc_type: str) -> dict | None:
    """Does the text of an annual report talk about the year the file name claims?

    Counts labels like '2025-26' (including in the removed running headers). If another
    year dominates, the file is probably misnamed or a duplicate of a different year.
    Returns None when the check does not apply."""
    if fiscal_year is None or doc_type != "annual_report":
        return None
    counts: Counter = Counter()
    for rec in records:
        haystack = rec["text"] + "\n" + "\n".join(rec.get("removed_lines", []))
        for m in YEAR_LABEL_RE.finditer(haystack):
            first, second = int(m.group(1)), int(m.group(2))
            if second == (first + 1) % 100:          # only consecutive years, e.g. 2025-26
                counts[f"{first}-{m.group(2)}"] += 1
    expected = expected_year_label(fiscal_year)
    top = counts.most_common(3)
    ok = None if not counts else (counts.most_common(1)[0][0] == expected)
    return {"expected": expected, "top_labels": top, "ok": ok}


# --------------------------------------------------------------------------- #
# Output + registry
# --------------------------------------------------------------------------- #
def write_pages(records: list[dict], out_dir: Path = PROCESSED_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{records[0]['doc_id']}.pages.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def load_pages(doc_id: str, processed_dir: Path = PROCESSED_DIR) -> Iterator[dict]:
    """Yield page records for a parsed document (used by later pipeline stages)."""
    path = processed_dir / f"{doc_id}.pages.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python src/parse.py parse <pdf>")
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def read_registry(path: Path = REGISTRY_PATH) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {row["doc_id"]: row for row in csv.DictReader(f)}


def write_registry(rows: dict[str, dict], path: Path = REGISTRY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS)
        writer.writeheader()
        for doc_id in sorted(rows):
            writer.writerow({k: rows[doc_id].get(k, "") for k in REGISTRY_FIELDS})


# --------------------------------------------------------------------------- #
# CLI commands
# --------------------------------------------------------------------------- #
def cmd_parse(args: argparse.Namespace) -> int:
    target = Path(args.path)
    pdfs = sorted(target.glob("*.pdf")) if target.is_dir() else [target]
    if not pdfs:
        print(f"No PDFs found in {target}")
        return 1

    registry = read_registry()
    for pdf in pdfs:
        sha = file_sha256(pdf)
        duplicates = [d for d, row in registry.items() if d != pdf.stem and row.get("sha256") == sha]
        for other in duplicates:
            print(f"! {pdf.name} is byte-for-byte identical to {other}.pdf (wrong file saved under this name?)")
        existing = registry.get(pdf.stem)
        jsonl = PROCESSED_DIR / f"{pdf.stem}.pages.jsonl"
        if existing and existing["sha256"] == sha and jsonl.exists() and not args.force:
            print(f"= {pdf.name}: unchanged, skipping (use --force to re-parse)")
            continue

        print(f"> Parsing {pdf.name} ...")
        records, summary = parse_pdf(pdf, detect_tables=args.tables, sort_blocks=args.sort)
        out = write_pages(records)
        registry[pdf.stem] = {
            **summary,
            "file": pdf.name,
            "sha256": sha,
            "parsed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        print(f"  pages: {summary['pages']}  low-text pages: {summary['low_text_pages']}  -> {out}")
        check = summary.get("year_check")
        if check and check["ok"] is False:
            seen = ", ".join(f"{label} (x{n})" for label, n in check["top_labels"])
            print(f"  ! file name says FY{summary['fiscal_year']} (expects '{check['expected']}') "
                  f"but the text mostly mentions: {seen}. Is this the right file?")
        elif check and check["ok"] is None:
            print(f"  ? no year labels like '{check['expected']}' found, so the file year could not be checked")
        if summary["fiscal_year"] is None:
            print("  ! file name did not match COMPANY_FYYYYY[_doctype].pdf; metadata is UNKNOWN")
        if summary["possibly_scanned"]:
            print("  ! over 20% of pages have almost no text: this PDF may be scanned and need OCR")
        if summary["page_number_offset"] is not None:
            print(f"  printed page number = pdf page + {summary['page_number_offset']}")
        if summary["boilerplate_patterns"]:
            print("  removed repeating header/footer patterns (check these look right):")
            for pat in summary["boilerplate_patterns"][:8]:
                print(f"    - {pat}")
            print("  inspect them with: python src/parse.py removed " + pdf.stem)
    write_registry(registry)
    return 0


def _print_utf8(text: str) -> None:
    """Windows consoles often can't print the rupee sign; force UTF-8 output."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    print(text)


def cmd_show(args: argparse.Namespace) -> int:
    for rec in load_pages(args.doc_id):
        if rec["pdf_page"] == args.page:
            header = (
                f"[{rec['doc_id']}] pdf_page={rec['pdf_page']} "
                f"printed_page={rec['printed_page']} label={rec['page_label'] or '-'} "
                f"chars={rec['n_chars']} low_text={rec['low_text']}"
            )
            body = f"headings: {rec['headings']}\n{'-' * 60}\n{rec['text']}"
            _print_utf8(f"{header}\n{body}")
            return 0
    print(f"Page {args.page} not found in {args.doc_id}")
    return 1


def search_pages(doc_id: str, phrases: list[str]) -> list[tuple[int, int, str]]:
    """Pages mentioning ANY phrase: (match_count, pdf_page, snippet), best first.
    Whole-word, case-insensitive, and tolerant of line breaks inside a phrase."""
    patterns = []
    for phrase in phrases:
        words = re.escape(" ".join(phrase.split())).replace(r"\ ", r"\s+")
        patterns.append(re.compile(rf"(?<!\w){words}(?!\w)", re.IGNORECASE))

    hits = []
    for rec in load_pages(doc_id):
        flat = " ".join(rec["text"].split())
        matches = [m for pat in patterns for m in pat.finditer(flat)]
        if matches:
            first = min(matches, key=lambda m: m.start())
            snippet = flat[max(0, first.start() - 60): first.end() + 60]
            hits.append((len(matches), rec["pdf_page"], snippet))
    hits.sort(key=lambda h: (-h[0], h[1]))
    return hits


def cmd_find(args: argparse.Namespace) -> int:
    """List pages that mention ANY of the given phrases."""
    hits = search_pages(args.doc_id, args.phrases)
    if not hits:
        print("No matches.")
        return 1
    label = " | ".join(args.phrases)
    lines = [f"{len(hits)} page(s) contain {label!r}. Top matches:"]
    for count, page, snippet in hits[: args.top]:
        lines.append(f"  pdf_page {page:>4}  x{count}  ...{snippet}...")
    _print_utf8("\n".join(lines))
    return 0


def cmd_units(args: argparse.Namespace) -> int:
    """Show which symbols precede amounts (crore/lakh/million/billion) in a parsed document."""
    counts = amount_prefixes([rec["text"] for rec in load_pages(args.doc_id)])
    if not counts:
        print("No amounts followed by crore/lakh/million/billion were found.")
        return 1
    lines = [f"Symbols directly before amounts in {args.doc_id} (after cleanup):"]
    for prefix, n in counts.most_common(12):
        note = "  <- rupee sign, good" if prefix == "\u20b9" else ""
        lines.append(f"  {prefix!r:>6}  x{n}{note}")
    lines.append("Anything else that is frequent may be another rupee-sign encoding to fix.")
    _print_utf8("\n".join(lines))
    return 0


def cmd_removed(args: argparse.Namespace) -> int:
    """Audit what was stripped as header/footer: nothing is lost silently."""
    if args.page is not None:
        for rec in load_pages(args.doc_id):
            if rec["pdf_page"] == args.page:
                _print_utf8(f"pdf_page {args.page} removed lines: {rec['removed_lines']}")
                return 0
        print(f"Page {args.page} not found in {args.doc_id}")
        return 1

    groups: dict[str, dict] = {}
    for rec in load_pages(args.doc_id):
        for line in rec["removed_lines"]:
            g = groups.setdefault(_norm_line(line), {"example": line, "pages": []})
            g["pages"].append(rec["pdf_page"])
    if not groups:
        print("Nothing was removed.")
        return 0
    lines = [f"Removed header/footer lines in {args.doc_id}:"]
    for g in sorted(groups.values(), key=lambda g: -len(g["pages"]))[: args.top]:
        pages = g["pages"]
        lines.append(f"  x{len(pages):>4} pages  e.g. {g['example']!r}  (first pages: {pages[:6]})")
    _print_utf8("\n".join(lines))
    return 0


def cmd_lowtext(args: argparse.Namespace) -> int:
    """List pages with almost no text (covers, dividers, image-only pages)."""
    rows = [(r["pdf_page"], r["n_chars"], r["text"][:60].replace("\n", " "))
            for r in load_pages(args.doc_id) if r["low_text"]]
    if not rows:
        print("No low-text pages.")
        return 0
    lines = [f"{len(rows)} low-text page(s) in {args.doc_id}:"]
    lines += [f"  pdf_page {page:>4}  chars={n:>3}  {preview!r}" for page, n, preview in rows]
    _print_utf8("\n".join(lines))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Page-accurate PDF parser")
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("parse", help="parse a PDF or a folder of PDFs")
    sp.add_argument("path")
    sp.add_argument("--tables", action="store_true", help="count tables per page (slower)")
    sp.add_argument("--sort", action="store_true", help="sort text blocks top-to-bottom")
    sp.add_argument("--force", action="store_true", help="re-parse even if unchanged")
    sp.set_defaults(func=cmd_parse)

    ss = sub.add_parser("show", help="print one parsed page to compare with the PDF")
    ss.add_argument("doc_id")
    ss.add_argument("page", type=int)
    ss.set_defaults(func=cmd_show)

    sf = sub.add_parser("find", help="list pages that mention any of the phrases")
    sf.add_argument("doc_id")
    sf.add_argument("phrases", nargs="+", help='e.g. "net interest margin" NIM')
    sf.add_argument("--top", type=int, default=15)
    sf.set_defaults(func=cmd_find)

    sr = sub.add_parser("removed", help="audit the header/footer lines that were stripped")
    sr.add_argument("doc_id")
    sr.add_argument("--page", type=int, help="show removed lines for one page")
    sr.add_argument("--top", type=int, default=25)
    sr.set_defaults(func=cmd_removed)

    sl = sub.add_parser("lowtext", help="list pages with almost no text")
    sl.add_argument("doc_id")
    sl.set_defaults(func=cmd_lowtext)

    su = sub.add_parser("units", help="check how currency symbols were extracted")
    su.add_argument("doc_id")
    su.set_defaults(func=cmd_units)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
