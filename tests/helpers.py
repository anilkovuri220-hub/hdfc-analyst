"""Shared builders for tests that need a small parsed-and-chunked corpus."""

from pathlib import Path

import chunker

DOC26 = "HDFCBANK_FY2026_annual_report"
DOC25 = "HDFCBANK_FY2025_annual_report"

# One distinctive fact per page. Each text is long enough not to count as a 'low-text' page.
CORPUS = {
    (2026, 1): "Net interest margin was 3.34 per cent for the year. NIM improved on a lower cost of funds across the book.",
    (2026, 2): "Gross NPA ratio was 1.24 per cent at year end. Asset quality remained stable across all retail segments.",
    (2026, 3): "Total deposits were \u20b9 31,05,250.5 crore. The CASA ratio stood at 34 per cent of total deposits.",
    (2026, 4): "The bank added 234 branches during the year. Branch expansion continues in semi-urban and rural areas.",
    (2026, 5): "Cybersecurity and technology risk management framework was reviewed by the board risk committee this year.",
    (2025, 1): "Net interest margin was 3.4 per cent for the year. NIM was supported by growth in higher yielding loans.",
    (2025, 2): "Gross NPA ratio was 1.33 per cent at year end. Credit costs remained within the expected range this year.",
    (2025, 3): "Total deposits were \u20b9 27,64,000 crore. The CASA ratio stood at 35 per cent of total deposits.",
}


def make_page(pdf_page, text, headings=None, removed=None, low_text=False,
              company="HDFCBANK", fy=2026, doc_type="annual_report", printed=None):
    return {
        "doc_id": f"{company}_FY{fy}_{doc_type}", "company": company, "fiscal_year": fy,
        "doc_type": doc_type, "pdf_page": pdf_page, "page_label": "", "printed_page": printed,
        "headings": headings or [], "removed_lines": removed or [],
        "n_chars": len(text), "low_text": low_text, "text": text,
    }


def write_chunked_corpus(processed_dir: Path, corpus=None) -> list[str]:
    """Chunk the synthetic corpus and write the parents/children files. Returns the doc ids."""
    corpus = corpus or CORPUS
    by_doc: dict[str, list[dict]] = {}
    for (fy, page), text in sorted(corpus.items()):
        rec = make_page(page, text, fy=fy)
        by_doc.setdefault(rec["doc_id"], []).append(rec)
    for doc_id, pages in by_doc.items():
        parents, children = chunker.chunk_document(pages)
        chunker.write_chunks(doc_id, parents, children, processed_dir)
    return sorted(by_doc)
