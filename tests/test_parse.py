"""Tests for src/parse.py. Run from the project root with:  pytest -v

Sections: helpers, file-name metadata, text normalisation, header/footer removal,
headings, page numbers and labels, tables, reading order, output files and
registry, command-line commands.
"""

import json
from pathlib import Path

import pymupdf
import pytest

import parse

DOC_ID = "HDFCBANK_FY2026_annual_report"
HEADER = "HDFC Bank Integrated Annual Report FY2026"
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]
N_PAGES = 7
BLANK_PAGE = 4          # 1-based: only header/footer, like a divider page
HEADING_PAGE = 2        # 1-based: has a large heading


# =========================================================================== #
# Helpers
# =========================================================================== #
def marker(page_number: int) -> str:
    """A token that appears only on one page, e.g. 'markeralpha' on page 1."""
    return f"marker{WORDS[page_number - 1]}"


def make_pdf(path: Path, pages: list[list[tuple]]) -> Path:
    """Build a PDF. Each page is a list of (x, y, text, fontsize) tuples."""
    doc = pymupdf.open()
    for items in pages:
        page = doc.new_page()
        for x, y, text, size in items:
            page.insert_text((x, y), text, fontsize=size)
    doc.save(path)
    doc.close()
    return path


def build_report_pdf(path: Path) -> None:
    """7 pages: repeating header, page-number footer, unique body text."""
    pages = []
    for i in range(1, N_PAGES + 1):
        items = [(50, 40, HEADER, 9), (300, 820, str(i + 10), 9)]  # printed page = pdf page + 10
        if i != BLANK_PAGE:
            y = 100
            if i == HEADING_PAGE:
                items.append((50, y, "Management Discussion and Analysis", 22))
                y += 40
            for j in range(6):
                items.append(
                    (50, y, f"Discussion {j} concerns {marker(i)} metrics and {WORDS[(i + j) % 7]} results.", 10)
                )
                y += 18
        pages.append(items)
    make_pdf(path, pages)


def body_lines(page_no: int, n: int = 10, start_y: int = 100) -> list[tuple]:
    """n body lines whose words (not just digits) differ from page to page."""
    return [
        (50, start_y + 16 * j, f"{WORDS[(page_no + j) % 7]} line{WORDS[j % 7]} topic{WORDS[page_no % 7]}{j * page_no}x", 10)
        for j in range(n)
    ]


@pytest.fixture()
def sample_pdf(tmp_path: Path) -> Path:
    pdf = tmp_path / f"{DOC_ID}.pdf"
    build_report_pdf(pdf)
    return pdf


@pytest.fixture()
def parsed_sample(sample_pdf, tmp_path, monkeypatch, capsys):
    """Sample PDF already parsed through the CLI inside a temp working folder."""
    monkeypatch.chdir(tmp_path)
    assert parse.main(["parse", str(sample_pdf)]) == 0
    capsys.readouterr()
    return sample_pdf


# =========================================================================== #
# File-name metadata
# =========================================================================== #
def test_filename_metadata():
    meta = parse.parse_filename(DOC_ID)
    assert meta == {"company": "HDFCBANK", "fiscal_year": 2026, "doc_type": "annual_report"}


def test_filename_defaults_and_variants():
    assert parse.parse_filename("ICICIBANK_FY2025")["doc_type"] == "annual_report"
    assert parse.parse_filename("hdfcbank_FY2024_Earnings_Call")["doc_type"] == "earnings_call"
    assert parse.parse_filename("hdfcbank_FY2024_pillar3")["company"] == "HDFCBANK"


def test_filename_that_does_not_match_is_unknown():
    meta = parse.parse_filename("random name")
    assert meta["company"] == "UNKNOWN" and meta["fiscal_year"] is None
    assert parse.parse_filename("HDFCBANK_2026_annual")["fiscal_year"] is None  # missing 'FY'


# =========================================================================== #
# Text normalisation
# =========================================================================== #
def test_ligatures_and_non_breaking_spaces_are_cleaned():
    assert parse.normalize_text("\ufb01nancial \ufb02ow") == "financial flow"
    assert parse.normalize_text("3.34\u00a0per\u00a0cent") == "3.34 per cent"


def test_blank_lines_collapse_and_trailing_spaces_trimmed():
    assert parse.normalize_text("a   \n\n\n\nb  \n") == "a\n\nb"


def test_footnote_markers_never_change_a_number():
    # Plain NFKC would turn 3.34\u00b9 into 3.341, silently changing the value.
    assert parse.normalize_text("NIM was 3.34\u00b9 per cent") == "NIM was 3.34[^1] per cent"
    assert parse.normalize_text("GNPA 1.24%\u00b2\u00b3") == "GNPA 1.24%[^23]"
    assert "3.341" not in parse.normalize_text("NIM 3.34\u00b9")


def test_rupee_backtick_is_normalised():
    assert parse.normalize_text("Net interest income was ` 1,28,686.0 crore") == \
        "Net interest income was \u20b9 1,28,686.0 crore"
    assert "`" not in parse.normalize_text("value `500")
    assert parse.normalize_text("the `quoted` word") == "the `quoted` word"


def test_rupee_h_is_normalised_but_not_real_labels():
    assert parse.normalize_text("Total Deposits: H 31,05,250.5 crore (YoY up 14.1 per cent)") == \
        "Total Deposits: \u20b9 31,05,250.5 crore (YoY up 14.1 per cent)"
    assert parse.normalize_text("Net Profit per Employee: H 0.35 crore").endswith("\u20b9 0.35 crore")
    assert parse.normalize_text("H1 FY26 results") == "H1 FY26 results"
    assert parse.normalize_text("See Annexure H 2 for details") == "See Annexure H 2 for details"
    assert parse.normalize_text("Section H 12 applies") == "Section H 12 applies"


def test_indian_number_formats_survive_untouched():
    text = "Total Deposits \u20b9 31,05,250.5 crore and advances \u20b9 27,64,000 crore"
    assert parse.normalize_text(text) == text


def test_amount_prefixes_counts_symbols():
    counts = parse.amount_prefixes(["Profit was \u20b9 1,200 crore and cost \u20b9 300 crore", "Assets were Rs 5,000 lakh"])
    assert counts["\u20b9"] == 2 and counts["Rs"] == 1


# =========================================================================== #
# Header / footer removal
# =========================================================================== #
def test_one_record_per_page_with_correct_numbers(sample_pdf):
    records, summary = parse.parse_pdf(sample_pdf)
    assert len(records) == N_PAGES and summary["pages"] == N_PAGES
    assert [r["pdf_page"] for r in records] == list(range(1, N_PAGES + 1))
    for r in records:
        if r["pdf_page"] == BLANK_PAGE:
            continue
        assert marker(r["pdf_page"]) in r["text"]
        assert not any(marker(k) in r["text"] for k in range(1, N_PAGES + 1) if k != r["pdf_page"])


def test_repeated_header_and_footer_removed(sample_pdf):
    records, _ = parse.parse_pdf(sample_pdf)
    assert all(HEADER not in r["text"] for r in records)
    assert records[0]["printed_page"] == "11" and records[6]["printed_page"] == "17"


def test_body_text_not_removed(sample_pdf):
    records, _ = parse.parse_pdf(sample_pdf)
    assert "Discussion 0 concerns" in records[0]["text"]
    assert "Discussion 5 concerns" in records[0]["text"]


def test_page_x_of_y_footer_removed(tmp_path):
    pages = [body_lines(i, 6) + [(250, 820, f"Page {i} of 7", 9)] for i in range(1, 8)]
    records, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert all("Page" not in r["text"].split("\n")[-1] for r in records)
    assert all(f"Page {r['pdf_page']} of 7" not in r["text"] for r in records)
    assert all(r["printed_page"] is None for r in records)  # not a pure number line
    assert "page # of #" in summary["boilerplate_patterns"]


def test_repeats_in_the_middle_of_a_page_are_kept(tmp_path):
    disclaimer = "Standard risk disclaimer applies here"
    pages = []
    for i in range(1, 8):
        lines = body_lines(i, 10)
        lines[5] = (50, lines[5][1], disclaimer, 10)  # a middle line, outside the top/bottom zone
        pages.append(lines)
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert all(disclaimer in r["text"] for r in records)


def test_short_documents_skip_boilerplate_removal(tmp_path):
    pages = [[(50, 40, "Running header text", 9)] + body_lines(i, 6) for i in range(1, 4)]
    records, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert all("Running header text" in r["text"] for r in records)
    assert summary["boilerplate_patterns"] == []


def test_repeated_zone_lines_are_treated_as_boilerplate(tmp_path):
    pages = [[(50, 40, "Running header text", 9), (50, 100, f"Unique content word{WORDS[i - 1]} here", 10)] for i in range(1, 7)]
    records, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert all("Running header text" not in r["text"] for r in records)
    assert any("running header text" in pat for pat in summary["boilerplate_patterns"])
    assert "word" + WORDS[2] in records[2]["text"]


# =========================================================================== #
# Low-text pages and scanned documents
# =========================================================================== #
def test_low_text_page_flagged(sample_pdf):
    records, summary = parse.parse_pdf(sample_pdf)
    flags = {r["pdf_page"]: r["low_text"] for r in records}
    assert flags[BLANK_PAGE] is True and flags[1] is False
    assert summary["low_text_pages"] == 1 and summary["possibly_scanned"] is False


def test_scanned_style_pdf_is_flagged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / "SCAN_FY2026_annual_report.pdf", [[] for _ in range(6)])
    _, summary = parse.parse_pdf(pdf)
    assert summary["possibly_scanned"] is True and summary["low_text_pages"] == 6
    parse.main(["parse", str(pdf)])
    assert "scanned" in capsys.readouterr().out.lower()


# =========================================================================== #
# Headings
# =========================================================================== #
def test_heading_candidate_detected(sample_pdf):
    records, _ = parse.parse_pdf(sample_pdf)
    assert "Management Discussion and Analysis" in records[HEADING_PAGE - 1]["headings"]
    assert records[0]["headings"] == []


def test_big_number_callout_is_not_a_heading(tmp_path):
    items = body_lines(1, 8) + [(50, 60, "2026", 30)]  # 4 digits: only the digit-only rule excludes it
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", [items]))
    assert records[0]["headings"] == []


def test_very_long_large_text_is_not_a_heading(tmp_path):
    long_text = "il " * 40  # 120 characters, set larger than the body
    items = body_lines(1, 8) + [(10, 60, long_text, 14)]
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", [items]))
    assert records[0]["headings"] == []


def test_at_most_three_headings_largest_first(tmp_path):
    heads = [(50, 50 + 40 * k, f"Heading {WORDS[k]}", 18 + k) for k in range(5)]
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", [body_lines(1, 12, 300) + heads]))
    # five candidates in sizes 18..22; the three largest survive, in reading order
    assert records[0]["headings"] == ["Heading charlie", "Heading delta", "Heading echo"]


# =========================================================================== #
# Page numbers and labels
# =========================================================================== #
def test_page_labels_read_from_pdf(tmp_path):
    doc = pymupdf.open()
    for i in range(5):
        doc.new_page().insert_text((50, 100), f"content {WORDS[i]} for this page", fontsize=10)
    doc.set_page_labels([
        {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
        {"startpage": 2, "prefix": "", "style": "D", "firstpagenum": 1},
    ])
    path = tmp_path / "T_FY2026.pdf"
    doc.save(path)
    doc.close()
    records, _ = parse.parse_pdf(path)
    assert [r["page_label"] for r in records] == ["i", "ii", "1", "2", "3"]
    assert [r["pdf_page"] for r in records] == [1, 2, 3, 4, 5]


# =========================================================================== #
# Tables
# =========================================================================== #
def test_table_counting_only_with_flag(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    x0, y0, cw, rh = 50, 100, 100, 25
    for r in range(4):
        for c in range(3):
            rect = pymupdf.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
            page.draw_rect(rect)
            page.insert_text((rect.x0 + 5, rect.y0 + 17), f"r{r}c{c}", fontsize=9)
    text_page = doc.new_page()
    text_page.insert_text((50, 100), "Just a paragraph of plain text here", fontsize=10)
    path = tmp_path / "T_FY2026.pdf"
    doc.save(path)
    doc.close()

    with_tables, _ = parse.parse_pdf(path, detect_tables=True)
    assert with_tables[0]["n_tables"] == 1 and with_tables[1]["n_tables"] == 0
    without, _ = parse.parse_pdf(path)
    assert "n_tables" not in without[0]


# =========================================================================== #
# Reading order
# =========================================================================== #
def test_sort_option_changes_block_order(tmp_path):
    items = [(50, 300, "BOTTOM block text", 10), (50, 100, "TOP block text", 10)]
    path = make_pdf(tmp_path / "T_FY2026.pdf", [items])
    unsorted, _ = parse.parse_pdf(path, sort_blocks=False)
    sorted_, _ = parse.parse_pdf(path, sort_blocks=True)
    assert unsorted[0]["text"].startswith("BOTTOM")
    assert sorted_[0]["text"].startswith("TOP")


# =========================================================================== #
# Output files, registry and re-parsing
# =========================================================================== #
def test_record_schema(sample_pdf):
    records, _ = parse.parse_pdf(sample_pdf)
    expected = {
        "doc_id", "company", "fiscal_year", "doc_type", "pdf_page", "page_label",
        "printed_page", "headings", "removed_lines", "n_chars", "low_text", "text",
    }
    assert set(records[0]) == expected
    assert records[0]["n_chars"] == len(records[0]["text"])
    assert records[0]["company"] == "HDFCBANK" and records[0]["fiscal_year"] == 2026


def test_jsonl_roundtrip_and_registry(parsed_sample, tmp_path):
    jsonl = tmp_path / f"data/processed/{DOC_ID}.pages.jsonl"
    rows = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == N_PAGES
    assert [r["text"] for r in parse.load_pages(DOC_ID)] == [r["text"] for r in rows]
    assert parse.read_registry()[DOC_ID]["pages"] == str(N_PAGES)


def test_jsonl_keeps_unicode_unescaped(tmp_path):
    rec = {"doc_id": "T_FY2026", "text": "Deposits \u20b9 31,05,250.5 crore"}
    out = parse.write_pages([rec], tmp_path)
    raw = out.read_bytes()
    assert "\u20b9".encode("utf-8") in raw and b"\\u20b9" not in raw


def test_unchanged_pdf_is_skipped_and_force_reparses(parsed_sample, capsys):
    parse.main(["parse", str(parsed_sample)])
    assert "unchanged" in capsys.readouterr().out
    parse.main(["parse", str(parsed_sample), "--force"])
    out = capsys.readouterr().out
    assert "Parsing" in out and "unchanged" not in out


def test_changed_pdf_is_reparsed(parsed_sample, capsys):
    make_pdf(parsed_sample.with_suffix(".tmp"), [[(50, 100, "completely different content here", 10)]])
    parsed_sample.write_bytes(parsed_sample.with_suffix(".tmp").read_bytes())
    parse.main(["parse", str(parsed_sample)])
    out = capsys.readouterr().out
    assert "Parsing" in out and "unchanged" not in out
    assert parse.read_registry()[DOC_ID]["pages"] == "1"


def test_registry_holds_several_documents_sorted(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "raw"
    folder.mkdir()
    for fy in (2025, 2023, 2024):
        make_pdf(folder / f"HDFCBANK_FY{fy}_annual_report.pdf", [[(50, 100, f"year {fy} content text", 10)]])
    assert parse.main(["parse", str(folder)]) == 0
    assert list(parse.read_registry()) == [f"HDFCBANK_FY{fy}_annual_report" for fy in (2023, 2024, 2025)]


# =========================================================================== #
# Command-line commands
# =========================================================================== #
def test_parse_empty_folder_returns_error(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "empty").mkdir()
    assert parse.main(["parse", str(tmp_path / "empty")]) == 1
    assert "No PDFs found" in capsys.readouterr().out


def test_unknown_file_name_prints_warning(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / "random report.pdf", [[(50, 100, "some content here for the page", 10)]])
    parse.main(["parse", str(pdf)])
    assert "did not match" in capsys.readouterr().out


def test_show_prints_page_and_reports_missing_page(parsed_sample, capsys):
    assert parse.main(["show", DOC_ID, "5"]) == 0
    assert marker(5) in capsys.readouterr().out
    assert parse.main(["show", DOC_ID, "999"]) == 1
    assert "not found" in capsys.readouterr().out


def test_find_basic_case_insensitive_and_counts(parsed_sample, capsys):
    assert parse.main(["find", DOC_ID, marker(3).upper()]) == 0
    out = capsys.readouterr().out
    assert "pdf_page    3" in out and "1 page(s)" in out


def test_find_no_match_returns_error(parsed_sample, capsys):
    assert parse.main(["find", DOC_ID, "phrase that is nowhere"]) == 1
    assert "No matches" in capsys.readouterr().out


def test_find_treats_special_characters_literally(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [
        [(50, 100, "Net Interest Margin (NIM) was 3.34% this year", 10)],
        [(50, 100, "A different figure 3x34 appears here instead", 10)],
    ])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    assert parse.main(["find", DOC_ID, "(NIM)"]) == 0
    assert "pdf_page    1" in capsys.readouterr().out
    assert parse.main(["find", DOC_ID, "3.34"]) == 0           # '.' is not a wildcard
    out = capsys.readouterr().out
    assert "pdf_page    1" in out and "pdf_page    2" not in out
    assert parse.main(["find", DOC_ID, "3.34%"]) == 0


def test_find_handles_line_breaks_and_whole_words(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [
        [(50, 100, "The Net Interest", 10), (50, 118, "Margin improved to 3.34 per cent.", 10)],
        [(50, 100, "The minimum balance rule changed.", 10)],
        [(50, 100, "NIM was stable this year.", 10)],
    ])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    assert parse.main(["find", DOC_ID, "net interest margin"]) == 0
    assert "pdf_page    1" in capsys.readouterr().out
    assert parse.main(["find", DOC_ID, "NIM"]) == 0
    out = capsys.readouterr().out
    assert "pdf_page    3" in out and "pdf_page    2" not in out
    assert parse.main(["find", DOC_ID, "net interest margin", "NIM"]) == 0
    out = capsys.readouterr().out
    assert "pdf_page    1" in out and "pdf_page    3" in out


def test_find_does_not_match_inside_longer_words(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [
        [(50, 100, "A nimble approach was used here", 10)],     # NIM at the START of a longer word
        [(50, 100, "Denim demand rose sharply", 10)],            # NIM at the END of a longer word
        [(50, 100, "The NIM was 3.34 per cent", 10)],
    ])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    assert parse.main(["find", DOC_ID, "NIM"]) == 0
    out = capsys.readouterr().out
    assert "pdf_page    3" in out and "pdf_page    1" not in out and "pdf_page    2" not in out


def test_find_ranks_pages_with_more_matches_first(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [
        [(50, 100, "NIM once", 10)],
        [(50, 100, "NIM and NIM and NIM again", 10)],
    ])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    parse.main(["find", DOC_ID, "NIM"])
    lines = [ln for ln in capsys.readouterr().out.splitlines() if "pdf_page" in ln]
    assert "pdf_page    2" in lines[0] and "x3" in lines[0]


def test_load_pages_for_missing_document_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(parse.load_pages("NOT_PARSED_FY2026", processed_dir=tmp_path))


def test_units_command_reports_symbols(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [
        [(50, 100, "Profit was ` 100 crore for the year", 10), (50, 120, "Loans were Rs 500 crore at year end", 10)],
    ])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    assert parse.main(["units", DOC_ID]) == 0
    out = capsys.readouterr().out
    assert "\u20b9" in out and "Rs" in out


def test_units_command_with_no_amounts_returns_error(parsed_sample, capsys):
    assert parse.main(["units", DOC_ID]) == 1
    assert "No amounts" in capsys.readouterr().out


# =========================================================================== #
# Page-number safety: numeric lines are only stripped if they ARE page numbers
# =========================================================================== #
def _pages_with_footer_numbers(footers, extra=None):
    """7 pages of body text, each with a footer number; extra maps page_no -> extra items."""
    pages = []
    for i, footer in zip(range(1, 8), footers):
        items = body_lines(i, 8) + [(250, 820, str(footer), 9)]
        items += (extra or {}).get(i, [])
        pages.append(items)
    return pages


def test_lone_number_near_page_edge_is_kept(tmp_path):
    """A real table value on its own line must never be deleted as a 'page number'."""
    footers = [i + 10 for i in range(1, 8)]
    pages = _pages_with_footer_numbers(footers, extra={3: [(50, 700, "2024", 10)]})
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert "2024" in records[2]["text"]
    assert "13" not in records[2]["text"].split()           # the real footer was removed
    assert records[2]["printed_page"] == "13"


def test_page_number_offset_detected(tmp_path):
    pages = _pages_with_footer_numbers([i + 10 for i in range(1, 8)])
    _, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert summary["page_number_offset"] == 10


def test_no_consistent_numbering_means_nothing_numeric_is_stripped(tmp_path):
    pages = _pages_with_footer_numbers([5, 9, 2, 7, 1, 8, 4])      # no pattern at all
    records, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert summary["page_number_offset"] is None
    assert all(r["printed_page"] is None for r in records)
    assert "5" in records[0]["text"].split() and "9" in records[1]["text"].split()


def test_offset_is_none_for_short_documents(tmp_path):
    pages = [body_lines(i, 6) + [(250, 820, str(i + 10), 9)] for i in range(1, 4)]
    _, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert summary["page_number_offset"] is None


def test_repeated_multi_number_strip_is_kept_as_content(tmp_path):
    pages = [body_lines(i, 6) + [(250, 820, "1 2 3", 9)] for i in range(1, 8)]
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert all("1 2 3" in r["text"] for r in records)


def test_page_numbers_that_skip_pages_are_only_stripped_where_they_match(tmp_path):
    footers = [11, 12, 13, 99, 15, 16, 17]       # page 4 breaks the pattern
    records, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", _pages_with_footer_numbers(footers)))
    assert summary["page_number_offset"] == 10
    assert records[3]["printed_page"] is None and "99" in records[3]["text"].split()
    assert records[4]["printed_page"] == "15"


# =========================================================================== #
# Audit trail: removed lines are recorded, not lost
# =========================================================================== #
def test_removed_lines_are_recorded_per_page(sample_pdf):
    records, summary = parse.parse_pdf(sample_pdf)
    assert HEADER in records[0]["removed_lines"] and "11" in records[0]["removed_lines"]
    assert summary["boilerplate_patterns"] == sorted({"hdfc bank integrated annual report fy#", "#"})


def test_section_style_running_headers_are_recorded(tmp_path):
    pages = []
    for i in range(1, 9):
        section = "Financial Statements" if i > 3 else "Statutory Reports"
        pages.append([(50, 40, section, 9)] + body_lines(i, 8))
    records, _ = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert records[0]["removed_lines"] == ["Statutory Reports"]
    assert records[5]["removed_lines"] == ["Financial Statements"]
    assert "Financial Statements" not in records[5]["text"]


def test_removed_command_summarises_and_shows_one_page(parsed_sample, capsys):
    assert parse.main(["removed", DOC_ID]) == 0
    out = capsys.readouterr().out
    assert HEADER in out and "x" in out and "pages" in out
    assert parse.main(["removed", DOC_ID, "--page", "2"]) == 0
    assert HEADER in capsys.readouterr().out
    assert parse.main(["removed", DOC_ID, "--page", "999"]) == 1


def test_removed_command_when_nothing_removed(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [body_lines(1, 5)])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    assert parse.main(["removed", DOC_ID]) == 0
    assert "Nothing was removed" in capsys.readouterr().out


def test_parse_command_prints_offset_and_pointer(sample_pdf, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    parse.main(["parse", str(sample_pdf)])
    out = capsys.readouterr().out
    assert "printed page number = pdf page + 10" in out
    assert f"python src/parse.py removed {DOC_ID}" in out


def test_lowtext_command_lists_pages(parsed_sample, capsys):
    assert parse.main(["lowtext", DOC_ID]) == 0
    out = capsys.readouterr().out
    assert "1 low-text page(s)" in out and f"pdf_page    {BLANK_PAGE}" in out


def test_lowtext_command_when_none(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = make_pdf(tmp_path / f"{DOC_ID}.pdf", [body_lines(1, 5)])
    parse.main(["parse", str(pdf)])
    capsys.readouterr()
    assert parse.main(["lowtext", DOC_ID]) == 0
    assert "No low-text pages" in capsys.readouterr().out


def test_numeric_strip_next_to_real_page_numbers_is_kept_and_does_not_crash(tmp_path):
    """Real page numbers AND a repeated '1 2 3' navigation strip on every page."""
    pages = []
    for i in range(1, 8):
        pages.append(body_lines(i, 8) + [(250, 800, "1 2 3", 9), (250, 820, str(i + 10), 9)])
    records, summary = parse.parse_pdf(make_pdf(tmp_path / "T_FY2026.pdf", pages))
    assert summary["page_number_offset"] == 10
    assert all("1 2 3" in r["text"] for r in records)           # strip kept as content
    assert all(r["printed_page"] == str(r["pdf_page"] + 10) for r in records)  # numbers still stripped


# =========================================================================== #
# Wrong-file protection: duplicates and fiscal-year mismatches
# =========================================================================== #
def _annual_report_pdf(path: Path, label: str = "2025-26", header_only: bool = False) -> Path:
    """Pages whose text (or running header) mention a fiscal-year label such as 2025-26."""
    pages = []
    for i in range(1, 8):
        items = body_lines(i, 6)
        if header_only:
            items.append((50, 40, f"Integrated Annual Report {label}", 9))
        else:
            items.append((50, 500, f"Results for the financial year {label} were strong", 10))
        pages.append(items)
    return make_pdf(path, pages)


def test_expected_year_label():
    assert parse.expected_year_label(2026) == "2025-26"
    assert parse.expected_year_label(2000) == "1999-00"
    assert parse.expected_year_label(2024) == "2023-24"


def test_year_check_passes_for_matching_file(tmp_path):
    pdf = _annual_report_pdf(tmp_path / "HDFCBANK_FY2026_annual_report.pdf", "2025-26")
    _, summary = parse.parse_pdf(pdf)
    assert summary["year_check"]["ok"] is True
    assert summary["year_check"]["expected"] == "2025-26"


def test_year_check_flags_a_misnamed_file(tmp_path):
    # FY2026 content saved under an FY2025 name: exactly the mistake that happened for real
    pdf = _annual_report_pdf(tmp_path / "HDFCBANK_FY2025_annual_report.pdf", "2025-26")
    _, summary = parse.parse_pdf(pdf)
    check = summary["year_check"]
    assert check["ok"] is False and check["expected"] == "2024-25"
    assert check["top_labels"][0][0] == "2025-26"


def test_year_check_counts_labels_in_removed_running_headers(tmp_path):
    pdf = _annual_report_pdf(tmp_path / "HDFCBANK_FY2025_annual_report.pdf", "2025-26", header_only=True)
    records, summary = parse.parse_pdf(pdf)
    assert all("2025-26" not in r["text"] for r in records)       # header was stripped from the text
    assert summary["year_check"]["ok"] is False                   # but it still counts as evidence


def test_year_check_accepts_long_form_and_ignores_non_consecutive_ranges(tmp_path):
    long_form = _annual_report_pdf(tmp_path / "A_FY2026_annual_report.pdf", "2025-2026")
    assert parse.parse_pdf(long_form)[1]["year_check"]["ok"] is True
    odd = make_pdf(tmp_path / "B_FY2026_annual_report.pdf",
                   [body_lines(i, 4) + [(50, 500, "Plan for 2025-30 and growth", 10)] for i in range(1, 4)])
    assert parse.parse_pdf(odd)[1]["year_check"]["ok"] is None     # '2025-30' is not a fiscal year


def test_year_check_skipped_or_undecided_when_not_applicable(tmp_path):
    other_type = _annual_report_pdf(tmp_path / "HDFCBANK_FY2026_earnings_call.pdf", "2024-25")
    assert parse.parse_pdf(other_type)[1]["year_check"] is None
    unknown_name = _annual_report_pdf(tmp_path / "random name.pdf", "2024-25")
    assert parse.parse_pdf(unknown_name)[1]["year_check"] is None
    no_labels = make_pdf(tmp_path / "C_FY2026_annual_report.pdf", [body_lines(i, 6) for i in range(1, 4)])
    assert parse.parse_pdf(no_labels)[1]["year_check"]["ok"] is None


def test_parse_command_warns_about_year_mismatch(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = _annual_report_pdf(tmp_path / "HDFCBANK_FY2025_annual_report.pdf", "2025-26")
    parse.main(["parse", str(pdf)])
    out = capsys.readouterr().out
    assert "expects '2024-25'" in out and "2025-26" in out and "right file" in out


def test_parse_command_is_quiet_when_year_matches(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    pdf = _annual_report_pdf(tmp_path / "HDFCBANK_FY2026_annual_report.pdf", "2025-26")
    parse.main(["parse", str(pdf)])
    out = capsys.readouterr().out
    assert "right file" not in out and "identical" not in out


def test_identical_files_under_different_names_are_flagged(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "raw"
    folder.mkdir()
    original = _annual_report_pdf(folder / "HDFCBANK_FY2026_annual_report.pdf", "2025-26")
    (folder / "HDFCBANK_FY2025_annual_report.pdf").write_bytes(original.read_bytes())   # the real mistake
    parse.main(["parse", str(folder)])
    out = capsys.readouterr().out
    assert "byte-for-byte identical" in out
    assert "HDFCBANK_FY2025_annual_report" in out and "HDFCBANK_FY2026_annual_report" in out


def test_replacing_a_wrong_file_with_the_right_one_reparses_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "raw"
    folder.mkdir()
    _annual_report_pdf(folder / "HDFCBANK_FY2026_annual_report.pdf", "2025-26")
    wrong = folder / "HDFCBANK_FY2025_annual_report.pdf"
    wrong.write_bytes((folder / "HDFCBANK_FY2026_annual_report.pdf").read_bytes())
    parse.main(["parse", str(folder)])
    capsys.readouterr()

    _annual_report_pdf(tmp_path / "fix.pdf", "2024-25")        # the correct FY2025 report
    wrong.write_bytes((tmp_path / "fix.pdf").read_bytes())
    parse.main(["parse", str(folder)])
    out = capsys.readouterr().out
    assert "identical" not in out and "right file" not in out
    registry = parse.read_registry()
    assert registry["HDFCBANK_FY2025_annual_report"]["sha256"] != registry["HDFCBANK_FY2026_annual_report"]["sha256"]
    first = next(parse.load_pages("HDFCBANK_FY2025_annual_report"))
    assert "2024-25" in " ".join(first["removed_lines"]) + first["text"]
    assert parse.parse_pdf(wrong)[1]["year_check"]["ok"] is True
