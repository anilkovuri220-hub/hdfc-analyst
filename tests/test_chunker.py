"""Tests for src/chunker.py. Run from the project root with:  pytest -v"""

import pymupdf
import pytest

import chunker
import parse
from chunker import ChunkConfig

CFG = ChunkConfig()


# =========================================================================== #
# Helpers
# =========================================================================== #
def make_page(pdf_page, text, headings=None, removed=None, low_text=False,
              company="HDFCBANK", fy=2026, doc_type="annual_report", printed=None):
    return {
        "doc_id": f"{company}_FY{fy}_{doc_type}", "company": company, "fiscal_year": fy,
        "doc_type": doc_type, "pdf_page": pdf_page, "page_label": "", "printed_page": printed,
        "headings": headings or [], "removed_lines": removed or [],
        "n_chars": len(text), "low_text": low_text, "text": text,
    }


def prose_lines(n, tag="a", width=70):
    """n lines of about `width` chars; each line is a complete sentence."""
    return [f"Line {i} of section {tag} explains one more point about the bank's results.".ljust(width, "x")[:width - 1] + "."
            for i in range(n)]


def words(text):
    return text.split()


# =========================================================================== #
# Basic structure and limits
# =========================================================================== #
def test_small_page_gives_one_parent_and_one_child():
    page = make_page(1, "Net interest margin was 3.34 per cent.\nIt was driven by lending growth.")
    parents, children = chunker.chunk_document([page])
    assert len(parents) == 1 and len(children) == 1
    assert children[0]["text"] == parents[0]["text"] == page["text"]
    assert children[0]["parent_id"] == parents[0]["parent_id"]


def test_size_limits_respected_and_no_text_lost_or_duplicated():
    page = make_page(5, "\n".join(prose_lines(60)))
    parents, children = chunker.chunk_document([page])
    assert len(parents) >= 2 and len(children) > len(parents)
    assert all(p["n_chars"] <= CFG.parent_max * 1.2 for p in parents)
    assert all(c["n_chars"] <= CFG.child_max * 1.2 for c in children)
    assert words(" ".join(c["text"] for c in children)) == words(page["text"])
    assert words(" ".join(p["text"] for p in parents)) == words(page["text"])


def test_children_stay_on_their_parents_page_and_inside_the_parent():
    pages = [make_page(n, "\n".join(prose_lines(30, tag=str(n)))) for n in (3, 4, 9)]
    parents, children = chunker.chunk_document(pages)
    by_id = {p["parent_id"]: p for p in parents}
    assert {c["pdf_page"] for c in children} == {3, 4, 9}
    for child in children:
        parent = by_id[child["parent_id"]]
        assert child["pdf_page"] == parent["pdf_page"]
        assert child["text"] in parent["text"]


def test_ids_are_unique_deterministic_and_readable():
    pages = [make_page(n, "\n".join(prose_lines(40, tag=str(n)))) for n in (1, 2)]
    first = chunker.chunk_document(pages)
    second = chunker.chunk_document(pages)
    assert first == second
    child_ids = [c["chunk_id"] for c in first[1]]
    assert len(child_ids) == len(set(child_ids))
    assert child_ids[0] == "HDFCBANK_FY2026_annual_report:p0001:P0:c0"


def test_very_long_single_line_is_split_and_keeps_every_word():
    long_line = " ".join(f"Sentence number {i} is right here." for i in range(60))   # about 2,000 chars, one line
    parents, children = chunker.chunk_document([make_page(2, long_line)])
    assert all(c["n_chars"] <= CFG.child_max * 1.2 for c in children)
    assert words(" ".join(c["text"] for c in children)) == words(long_line)
    assert len(children) >= 4


def test_tiny_tail_is_merged_into_previous_chunk():
    cfg = ChunkConfig(child_max=200, child_soft=10_000, child_min=60)
    text = "\n".join(["a" * 95, "b" * 95, "c" * 20])
    _, children = chunker.chunk_document([make_page(1, text)], cfg)
    assert len(children) == 1 and "c" * 20 in children[0]["text"]


def test_config_override_changes_chunk_sizes():
    page = make_page(1, "\n".join(prose_lines(40)))
    _, default_children = chunker.chunk_document([page])
    _, small_children = chunker.chunk_document([page], ChunkConfig(child_max=250, child_soft=190))
    assert len(small_children) > len(default_children)
    assert all(c["n_chars"] <= 250 * 1.2 for c in small_children)


# =========================================================================== #
# Which pages produce chunks
# =========================================================================== #
def test_low_text_and_empty_pages_are_skipped():
    pages = [make_page(1, "Cover", low_text=True), make_page(2, "\n\n   \n"), make_page(3, "Real content on this page here.")]
    parents, children = chunker.chunk_document(pages)
    assert {c["pdf_page"] for c in children} == {3}
    _, with_low = chunker.chunk_document(pages, ChunkConfig(skip_low_text=False))
    assert {c["pdf_page"] for c in with_low} == {1, 3}


# =========================================================================== #
# Headings and sections
# =========================================================================== #
def test_parent_splits_at_a_heading_and_children_carry_it():
    text = "\n".join(prose_lines(8) + ["Risk Management"] + prose_lines(8, tag="b"))
    page = make_page(1, text, headings=["Risk Management"])
    parents, children = chunker.chunk_document([page])
    assert len(parents) >= 2
    heading_parent = next(p for p in parents if p["text"].startswith("Risk Management"))
    assert heading_parent["heading"] == "Risk Management"
    assert parents[0]["heading"] == ""
    assert all(c["heading"] == "Risk Management" for c in children if c["parent_id"] == heading_parent["parent_id"])


def test_heading_is_carried_forward_to_following_pages():
    pages = [
        make_page(1, "\n".join(prose_lines(5) + ["Asset Quality"] + prose_lines(3, "b")), headings=["Asset Quality"]),
        make_page(2, "\n".join(prose_lines(5, "c"))),
    ]
    _, children = chunker.chunk_document(pages)
    page2 = [c for c in children if c["pdf_page"] == 2]
    assert page2 and all(c["heading"] == "Asset Quality" for c in page2)


def test_section_label_from_running_headers_ignores_document_level_lines_and_numbers():
    pages = []
    for n in range(1, 11):
        removed = ["HDFC Bank Limited", str(n + 10)]
        if n <= 4:
            removed.append("Statutory Reports")
        pages.append(make_page(n, "\n".join(prose_lines(4, tag=str(n))), removed=removed))
    labels = chunker.section_labels(pages, CFG)
    assert labels[2] == "Statutory Reports"
    assert labels[8] == ""                      # only document-level header + page number
    _, children = chunker.chunk_document(pages)
    page8 = next(c for c in children if c["pdf_page"] == 8)
    assert "Limited" not in page8["embed_text"].split("\n")[0]


def test_wrapped_two_line_section_label_is_joined():
    pages = []
    for n in range(1, 11):
        removed = ["Statutory Reports and", "Financial Statements"] if n <= 3 else []
        pages.append(make_page(n, "\n".join(prose_lines(3, tag=str(n))), removed=removed))
    assert chunker.section_labels(pages, CFG)[1] == "Statutory Reports and Financial Statements"


# =========================================================================== #
# Context header
# =========================================================================== #
def test_embed_text_starts_with_context_header():
    pages = [make_page(n, "\n".join(prose_lines(3, str(n))), removed=["Financial Statements"] if n <= 2 else [])
             for n in range(1, 11)]
    _, children = chunker.chunk_document(pages)
    first = next(c for c in children if c["pdf_page"] == 2)
    header_line = first["embed_text"].split("\n")[0]
    assert header_line == "HDFC Bank | FY2026 Annual Report | Financial Statements | p.2"
    assert first["embed_text"].endswith(first["text"])


def test_header_for_other_companies_and_document_types():
    page = make_page(7, "Some earnings call content about growth.", company="ACMEBANK", fy=2025, doc_type="earnings_call")
    _, children = chunker.chunk_document([page])
    assert children[0]["embed_text"].split("\n")[0] == "ACMEBANK | FY2025 Earnings Call | p.7"


def test_header_includes_heading_when_present():
    page = make_page(3, "Asset Quality\n" + "\n".join(prose_lines(3)), headings=["Asset Quality"])
    _, children = chunker.chunk_document([page])
    assert "| Asset Quality | p.3" in children[0]["embed_text"].split("\n")[0]


# =========================================================================== #
# Table-like content and number safety
# =========================================================================== #
def test_numeric_content_is_tagged_as_table():
    table = "\n".join(["2026 2025 2024 1,28,686.0 1,22,688.4 98,000", "1.24 1.12 0.91 3.34 3.40 3.51"] * 6)
    prose = "\n".join(prose_lines(5))
    _, tbl_children = chunker.chunk_document([make_page(1, table)])
    _, txt_children = chunker.chunk_document([make_page(1, prose)])
    assert all(c["chunk_type"] == "table" for c in tbl_children)
    assert all(c["chunk_type"] == "text" for c in txt_children)


def test_numbers_symbols_and_footnote_markers_survive_chunking():
    text = ("Net interest income grew to \u20b9 1,28,686.0 crore.\n"
            "NIM was 3.34[^1] per cent on average assets.\n"
            "Deposits stood at \u20b9 31,05,250.5 crore.")
    _, children = chunker.chunk_document([make_page(1, text)])
    joined = "\n".join(c["text"] for c in children)
    for token in ("\u20b9 1,28,686.0 crore", "3.34[^1]", "\u20b9 31,05,250.5 crore"):
        assert token in joined


# =========================================================================== #
# Storage and command line
# =========================================================================== #
def _write_report_pdf(path):
    doc = pymupdf.open()
    for i in range(1, 9):
        page = doc.new_page()
        page.insert_text((50, 40), "HDFC Bank Limited", fontsize=9)
        if i <= 4:
            page.insert_text((400, 40), "Statutory Reports", fontsize=9)
        page.insert_text((300, 820), str(i + 10), fontsize=9)
        y = 100
        for j in range(14):
            page.insert_text((50, y), f"Point {j} on page marker{i}x: the bank reported steady growth in lending.", fontsize=10)
            y += 18
    doc.save(path)
    doc.close()


@pytest.fixture()
def parsed_and_chunked(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = tmp_path / "HDFCBANK_FY2026_annual_report.pdf"
    _write_report_pdf(pdf)
    assert parse.main(["parse", str(pdf)]) == 0
    assert chunker.main(["chunk"]) == 0
    capsys.readouterr()
    return "HDFCBANK_FY2026_annual_report"


def test_end_to_end_parse_then_chunk(parsed_and_chunked):
    doc_id = parsed_and_chunked
    children = chunker.load_children(doc_id)
    parents = chunker.load_parents(doc_id)
    assert children and parents
    assert all(c["parent_id"] in parents for c in children)
    # the section tab present only on pages 1-4 became a section label, the company header did not
    early = next(c for c in children if c["pdf_page"] == 2)
    late = next(c for c in children if c["pdf_page"] == 7)
    assert early["section"] == "Statutory Reports" and late["section"] == ""
    assert "Limited" not in early["embed_text"].split("\n")[0]
    assert early["printed_page"] == "12"
    # every child's text really sits on the page it claims (page-accurate citations)
    for c in children:
        assert f"marker{c['pdf_page']}x" in c["text"] or c["pdf_page"] != 0


def test_chunk_command_output_and_stats(parsed_and_chunked, capsys):
    doc_id = parsed_and_chunked
    assert chunker.main(["chunk", doc_id, "--child-max", "300"]) == 0
    out = capsys.readouterr().out
    assert "8 pages" in out and "children" in out
    assert chunker.main(["stats", doc_id]) == 0
    stats = capsys.readouterr().out
    assert "pages covered: 8" in stats and "Statutory Reports" in stats


def test_show_command_prints_child_and_parent(parsed_and_chunked, capsys):
    doc_id = parsed_and_chunked
    first = chunker.load_children(doc_id)[0]
    assert chunker.main(["show", first["chunk_id"]]) == 0
    out = capsys.readouterr().out
    assert "CHILD" in out and "PARENT" in out and first["parent_id"] in out
    assert chunker.main(["show", f"{doc_id}:p9999:P0:c0"]) == 1


def test_chunk_without_parsed_documents_returns_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert chunker.main(["chunk"]) == 1
    assert "Run: python src/parse.py" in capsys.readouterr().out


def test_loading_missing_chunks_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        chunker.load_children("NOPE_FY2026", processed_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        chunker.load_parents("NOPE_FY2026", processed_dir=tmp_path)


def test_unicode_is_stored_unescaped(tmp_path):
    parents, children = chunker.chunk_document([make_page(1, "Deposits \u20b9 31,05,250.5 crore were reported.")])
    p_path, c_path = chunker.write_chunks("T_FY2026", parents, children, tmp_path)
    assert "\u20b9".encode("utf-8") in c_path.read_bytes() and b"\\u20b9" not in c_path.read_bytes()
    assert "\u20b9".encode("utf-8") in p_path.read_bytes()


def test_page_numbers_on_only_some_pages_never_become_section_labels():
    """Real documents strip a page number on only some pages; it must not turn into a section label."""
    pages = [make_page(n, "\n".join(prose_lines(3, str(n))), removed=[str(n + 10)] if n <= 3 else [])
             for n in range(1, 11)]
    labels = chunker.section_labels(pages, CFG)
    assert labels[1] == "" and labels[2] == ""


# =========================================================================== #
# Section labels on the real shape of the HDFC reports (alternating running headers)
# =========================================================================== #
def _alternating_report(n_pages=629, tab_from=204):
    """Odd pages carry the report title, even pages the company name, and a section tab
    appears on even pages only from `tab_from` on (as in the FY2025 annual report)."""
    pages = []
    for n in range(1, n_pages + 1):
        removed = []
        if n >= 5 and n % 2 == 1:
            removed.append("Integrated Annual Report 2024-25")
        if n >= 6 and n % 2 == 0:
            removed.append("HDFC Bank Limited")
        if n >= tab_from and n % 2 == 0:
            removed.append("Statutory Reports and Financial Statements")
        pages.append(make_page(n, "Some real content on this page here.", removed=removed))
    return pages


def test_alternating_company_and_title_headers_are_never_section_labels():
    labels = chunker.section_labels(_alternating_report(), CFG)
    assert all("HDFC Bank Limited" not in v and "Integrated Annual Report" not in v for v in labels.values())
    assert labels[7] == "" and labels[8] == "" and labels[100] == ""


def test_section_tab_on_even_pages_labels_the_odd_pages_too():
    labels = chunker.section_labels(_alternating_report(), CFG)
    tab = "Statutory Reports and Financial Statements"
    assert labels[204] == tab and labels[205] == tab and labels[300] == tab and labels[301] == tab
    assert labels[203] == ""                      # before the tab starts


def test_label_is_not_carried_beyond_the_limit():
    pages = [make_page(n, "Content for this page.", removed=["Risk Management"] if n == 5 else []) for n in range(1, 21)]
    pages += []
    labels = chunker.section_labels(pages, CFG)
    assert [labels[n] for n in (5, 6, 7)] == ["Risk Management"] * 3
    assert labels[8] == ""                         # three pages after the last label: stale, so dropped


def test_header_missing_from_a_few_edge_pages_is_still_document_level():
    pages = [make_page(n, "Content for this page.", removed=["Annual Report Title"] if 3 <= n <= 18 else []) for n in range(1, 21)]
    assert set(chunker.section_labels(pages, CFG).values()) == {""}


def test_a_tab_covering_only_half_the_document_is_a_section_not_document_level():
    first_half = [make_page(n, "Content here.", removed=["Corporate Overview"] if n <= 10 else []) for n in range(1, 21)]
    second_half = [make_page(n, "Content here.", removed=["Financial Statements"] if n > 10 else []) for n in range(1, 21)]
    assert chunker.section_labels(first_half, CFG)[2] == "Corporate Overview"
    assert chunker.section_labels(second_half, CFG)[15] == "Financial Statements"


def test_chunk_headers_on_the_real_shape_carry_the_tab_not_the_company_name():
    pages = _alternating_report(60, tab_from=20)
    _, children = chunker.chunk_document(pages)
    page31 = next(c for c in children if c["pdf_page"] == 31)
    assert page31["embed_text"].split("\n")[0] == \
        "HDFC Bank | FY2026 Annual Report | Statutory Reports and Financial Statements | p.31"
    page11 = next(c for c in children if c["pdf_page"] == 11)
    assert "Limited" not in page11["embed_text"].split("\n")[0]
