"""Tests for src/evaluate.py (golden-set format, checker, and suggest). Run with:  pytest -v"""

import json
from pathlib import Path

import pytest

import evaluate
import parse

DOC = "HDFCBANK_FY2026_annual_report"


# =========================================================================== #
# Helpers
# =========================================================================== #
def make_row(**over):
    row = {
        "id": "G001", "category": "numeric_lookup", "question": "What was the NIM in FY2026?",
        "docs": [DOC], "search_hints": ["net interest margin"], "expected_answer": "3.34 per cent",
        "expected_pages": [{"doc_id": DOC, "pdf_page": 2}], "evidence_terms": ["net interest margin", "3.34"],
        "must_abstain": False, "verified": True, "notes": "",
    }
    row.update(over)
    return row


def write_golden(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    return path


def page_record(doc_id, pdf_page, text):
    return {"doc_id": doc_id, "pdf_page": pdf_page, "text": text}


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    """Temp project folder with two parsed pages of the sample document."""
    monkeypatch.chdir(tmp_path)
    parse.write_pages([
        page_record(DOC, 1, "Cover page with little else."),
        page_record(DOC, 2, "The Net Interest\nMargin was 3.34 per cent. Deposits were \u20b9 31,05,250.5 crore."),
        page_record(DOC, 3, "Gross NPA was 1.24 per cent at year end."),
    ])
    return tmp_path


def run_check(rows):
    return evaluate.check_rows(rows)


# =========================================================================== #
# Loading
# =========================================================================== #
def test_load_golden_reads_rows_and_unicode(tmp_path):
    path = write_golden(tmp_path / "g.jsonl", [make_row(expected_answer="\u20b91,28,686.0 crore")])
    rows, errors = evaluate.load_golden(path)
    assert errors == [] and rows[0]["expected_answer"] == "\u20b91,28,686.0 crore"


def test_load_golden_reports_bad_json_line_and_keeps_the_rest(tmp_path):
    path = tmp_path / "g.jsonl"
    path.write_text(json.dumps(make_row()) + "\n{not json}\n\n" + json.dumps(make_row(id="G002")) + "\n", encoding="utf-8")
    rows, errors = evaluate.load_golden(path)
    assert [r["id"] for r in rows] == ["G001", "G002"]
    assert len(errors) == 1 and errors[0].startswith("line 2")


def test_load_golden_missing_file(tmp_path):
    rows, errors = evaluate.load_golden(tmp_path / "nope.jsonl")
    assert rows == [] and "not found" in errors[0]


# =========================================================================== #
# Row checks: mistakes (errors) versus work waiting for you (todo)
# =========================================================================== #
def test_a_complete_verified_row_has_no_errors_or_todo(workdir):
    assert run_check([make_row()]) == ([], [])


def test_missing_fields_duplicate_ids_unknown_category_and_empty_question(workdir):
    incomplete = {"id": "G009", "category": "narrative"}
    errors, _ = run_check([make_row(), make_row(), make_row(id="G003", category="made_up"),
                           make_row(id="G004", question="  "), incomplete])
    text = "\n".join(errors)
    assert "G001: duplicate id" in text
    assert "G003: unknown category 'made_up'" in text
    assert "G004: empty question" in text
    assert "G009: missing fields" in text


def test_unanswered_rows_are_todo_not_errors(workdir):
    errors, todo = run_check([make_row(expected_answer="", expected_pages=[], evidence_terms=[], verified=False)])
    assert errors == []
    assert any("write the expected answer" in t for t in todo)
    assert any("add expected pages" in t for t in todo)


def test_page_that_does_not_exist_is_an_error(workdir):
    errors, _ = run_check([make_row(expected_pages=[{"doc_id": DOC, "pdf_page": 99}])])
    assert any("has no page 99" in e for e in errors)


def test_document_not_parsed_is_todo_reported_once(workdir):
    other = "HDFCBANK_FY2024_annual_report"
    row = make_row(expected_pages=[{"doc_id": other, "pdf_page": p} for p in (1, 2, 3)])
    errors, todo = run_check([row])
    assert errors == [] and len([t for t in todo if "not parsed yet" in t]) == 1


def test_evidence_terms_must_appear_on_the_expected_pages(workdir):
    errors, _ = run_check([make_row(evidence_terms=["net interest margin", "9.99"])])
    assert errors == ["G001: evidence term '9.99' not found on the expected pages"]


def test_evidence_matching_ignores_case_line_breaks_and_handles_indian_numbers(workdir):
    row = make_row(evidence_terms=["NET INTEREST MARGIN", "31,05,250.5", "\u20b9 31,05,250.5 crore"])
    assert run_check([row]) == ([], [])


def test_evidence_can_be_spread_across_several_expected_pages(workdir):
    row = make_row(expected_pages=[{"doc_id": DOC, "pdf_page": 2}, {"doc_id": DOC, "pdf_page": 3}],
                   evidence_terms=["3.34", "gross npa"])
    assert run_check([row]) == ([], [])


def test_verified_row_needs_evidence_terms(workdir):
    errors, _ = run_check([make_row(evidence_terms=[], verified=True)])
    assert any("need at least one evidence term" in e for e in errors)
    errors, _ = run_check([make_row(evidence_terms=[], verified=False)])
    assert errors == []


# =========================================================================== #
# Abstain and out-of-scope questions
# =========================================================================== #
def test_abstain_rules(workdir):
    good = make_row(id="G010", category="abstain", expected_pages=[], evidence_terms=[], must_abstain=True)
    assert run_check([good]) == ([], [])
    with_pages = make_row(id="G011", category="abstain", must_abstain=True)
    forgot_flag = make_row(id="G012", category="abstain", expected_pages=[], must_abstain=False)
    wrong_category = make_row(id="G013", must_abstain=True)
    errors, _ = run_check([with_pages, forgot_flag, wrong_category])
    text = "\n".join(errors)
    assert "G011: abstain questions must not list expected pages" in text
    assert "G012: abstain questions need must_abstain = true" in text
    assert "G013: must_abstain is true but category is 'numeric_lookup'" in text


def test_out_of_scope_needs_no_pages_or_todo(workdir):
    row = make_row(id="G020", category="out_of_scope", expected_answer="", expected_pages=[], evidence_terms=[], verified=False)
    assert run_check([row]) == ([], [])
    with_pages = make_row(id="G021", category="out_of_scope")
    assert any("must not list expected pages" in e for e in run_check([with_pages])[0])


# =========================================================================== #
# check command
# =========================================================================== #
def test_check_command_summary_and_exit_codes(workdir, capsys):
    good = write_golden(workdir / "eval/ok.jsonl", [make_row(), make_row(id="G002", category="narrative", expected_answer="",
                                                                        expected_pages=[], evidence_terms=[], verified=False)])
    assert evaluate.main(["check", "--file", str(good)]) == 0                  # todo only: not a failure
    out = capsys.readouterr().out
    assert "2 questions" in out and "1 verified" in out and "waiting for you" in out

    bad = write_golden(workdir / "eval/bad.jsonl", [make_row(evidence_terms=["9.99"])])
    assert evaluate.main(["check", "--file", str(bad)]) == 1
    assert "ERROR" in capsys.readouterr().out

    clean = write_golden(workdir / "eval/clean.jsonl", [make_row()])
    assert evaluate.main(["check", "--file", str(clean)]) == 0
    assert "All checks passed" in capsys.readouterr().out


def test_check_command_counts_categories_and_truncates_todo(workdir, capsys):
    rows = [make_row(id=f"G{i:03d}", expected_answer="", expected_pages=[], evidence_terms=[], verified=False) for i in range(1, 8)]
    path = write_golden(workdir / "eval/many.jsonl", rows)
    evaluate.main(["check", "--file", str(path), "--max-todo", "3"])
    out = capsys.readouterr().out
    assert "  7  numeric_lookup" in out
    assert "and 11 more" in out


def test_check_command_on_missing_file_fails(workdir, capsys):
    assert evaluate.main(["check", "--file", str(workdir / "missing.jsonl")]) == 1


# =========================================================================== #
# suggest command
# =========================================================================== #
def test_suggest_lists_candidate_pages_for_rows_without_pages(workdir, capsys):
    path = write_golden(workdir / "eval/s.jsonl", [
        make_row(id="G001", expected_pages=[], evidence_terms=[], verified=False, search_hints=["gross NPA"]),
    ])
    assert evaluate.main(["suggest", "--file", str(path)]) == 0
    out = capsys.readouterr().out
    assert "G001" in out and "pdf_page    3" in out and "1.24 per cent" in out


def test_suggest_skips_rows_that_are_done_or_have_nothing_to_search(workdir, capsys):
    path = write_golden(workdir / "eval/s.jsonl", [
        make_row(id="G001"),                                                   # already has pages
        make_row(id="G002", category="abstain", expected_pages=[], must_abstain=True),
        make_row(id="G003", expected_pages=[], search_hints=[]),               # no hints
    ])
    evaluate.main(["suggest", "--file", str(path)])
    assert "Nothing to suggest" in capsys.readouterr().out


def test_suggest_handles_unparsed_documents_and_no_matches(workdir, capsys):
    path = write_golden(workdir / "eval/s.jsonl", [
        make_row(id="G001", expected_pages=[], docs=["HDFCBANK_FY2024_annual_report"], search_hints=["x"]),
        make_row(id="G002", expected_pages=[], search_hints=["phrase nowhere in the pages"]),
    ])
    evaluate.main(["suggest", "--file", str(path)])
    out = capsys.readouterr().out
    assert "not parsed yet" in out and "no matches" in out


# =========================================================================== #
# The shipped draft file
# =========================================================================== #
def test_shipped_golden_file_is_valid_and_complete():
    path = Path(__file__).resolve().parent.parent / "eval" / "golden.jsonl"
    rows, load_errors = evaluate.load_golden(path)
    assert load_errors == []
    assert len(rows) == 25
    errors, _ = evaluate.check_rows(rows)        # run without parsed documents: only schema is checked
    assert errors == []
    ids = [r["id"] for r in rows]
    assert ids == [f"G{i:03d}" for i in range(1, 26)]
    categories = {r["category"] for r in rows}
    assert categories <= evaluate.CATEGORIES
    assert all(r["verified"] is False for r in rows)          # nothing is marked verified until YOU check it
    assert sum(1 for r in rows if r["must_abstain"]) == 1


def test_known_facts_in_the_shipped_file_match_your_find_output():
    path = Path(__file__).resolve().parent.parent / "eval" / "golden.jsonl"
    rows = {r["id"]: r for r in evaluate.load_golden(path)[0]}
    assert [p["pdf_page"] for p in rows["G001"]["expected_pages"]] == [16, 44, 247, 248, 254]
    assert rows["G003"]["expected_pages"] == [{"doc_id": "HDFCBANK_FY2026_annual_report", "pdf_page": 248}]


# =========================================================================== #
# Retrieval scoring
# =========================================================================== #
from types import SimpleNamespace

import embed
import indexer
import search
from helpers import DOC25 as D25, DOC26 as D26, write_chunked_corpus


def fake_results(*pairs):
    return [SimpleNamespace(doc_id=d, pdf_page=p) for d, p in pairs]


def test_rank_of_first_hit_and_expected_set():
    row = make_row(expected_pages=[{"doc_id": D26, "pdf_page": 3}, {"doc_id": D25, "pdf_page": 3}])
    expected = evaluate.expected_set(row)
    assert expected == {(D26, 3), (D25, 3)}
    assert evaluate.rank_of_first_hit(fake_results((D26, 1), (D25, 3), (D26, 3)), expected) == 2
    assert evaluate.rank_of_first_hit(fake_results((D26, 1)), expected) is None
    assert evaluate.rank_of_first_hit([], expected) is None


def test_summarize_retrieval_hit_rate_and_mrr_overall_and_per_category():
    scored = [
        {"category": "numeric_lookup", "rank": 1}, {"category": "numeric_lookup", "rank": None},
        {"category": "narrative", "rank": 2}, {"category": "narrative", "rank": 4},
    ]
    summary = evaluate.summarize_retrieval(scored)
    assert summary["overall"] == {"n": 4, "hits": 3, "hit_rate": 0.75, "mrr": (1 + 0.5 + 0.25) / 4}
    assert summary["by_category"]["numeric_lookup"] == {"n": 2, "hits": 1, "hit_rate": 0.5, "mrr": 0.5}
    assert summary["by_category"]["narrative"]["mrr"] == (0.5 + 0.25) / 2
    assert evaluate.summarize_retrieval([])["overall"]["hit_rate"] == 0.0


@pytest.fixture()
def searcher(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    indexer.build_index(write_chunked_corpus(tmp_path / "data/processed"), embed.HashEmbedder())
    return search.load_searcher("stub")


def ret_row(rid, question, pages, **over):
    fields = {"docs": [D26], "verified": True}
    fields.update(over)
    return make_row(id=rid, question=question, expected_pages=[{"doc_id": d, "pdf_page": p} for d, p in pages], **fields)


def test_run_retrieval_scores_hits_misses_and_skips_rows_without_evidence(searcher):
    rows = [
        ret_row("G001", "What was the net interest margin in FY2026?", [(D26, 1)]),
        ret_row("G002", "What was the net interest margin in FY2026?", [(D25, 3)]),          # other year: filtered out, a miss
        make_row(id="G003", category="abstain", expected_pages=[], must_abstain=True),
        ret_row("G004", "something", []),                                                      # no pages yet
    ]
    scored = evaluate.run_retrieval(rows, searcher, k=5)
    assert [s["id"] for s in scored] == ["G001", "G002"]
    assert scored[0]["rank"] == 1 and scored[0]["found"] == 1 and scored[0]["expected"] == 1
    assert scored[1]["rank"] is None and scored[0]["ms"] > 0 and scored[0]["top"][0] == "FY2026 p.1"


def test_only_verified_filter(searcher):
    rows = [ret_row("G001", "net interest margin FY2026", [(D26, 1)]),
            ret_row("G002", "net interest margin FY2026", [(D26, 1)], verified=False)]
    assert [s["id"] for s in evaluate.run_retrieval(rows, searcher, only_verified=True)] == ["G001"]
    assert len(evaluate.run_retrieval(rows, searcher)) == 2


def test_year_in_the_question_becomes_a_filter_and_fixes_the_ranking(searcher):
    row = ret_row("G001", "What was the net interest margin in FY2026?", [(D26, 1)])
    off = evaluate.run_retrieval([row], searcher, k=1, infer_year=False)[0]
    on = evaluate.run_retrieval([row], searcher, k=1, infer_year=True)[0]
    assert off["rank"] is None and off["top"] == ["FY2025 p.1"]            # without the filter FY2025 wins
    assert on["rank"] == 1 and on["top"] == ["FY2026 p.1"]


def test_filter_docs_restricts_to_the_questions_own_documents(searcher):
    row = ret_row("G001", "total deposits CASA ratio", [(D26, 3)])
    assert evaluate.run_retrieval([row], searcher, k=1)[0]["rank"] is None                 # FY2025 p.3 ties and wins
    assert evaluate.run_retrieval([row], searcher, k=1, filter_docs=True)[0]["rank"] == 1


def test_k_decides_whether_a_lower_ranked_page_counts(searcher):
    row = ret_row("G001", "net interest margin was 3.4 per cent", [(D26, 1)])
    assert evaluate.run_retrieval([row], searcher, k=1)[0]["rank"] is None
    scored = evaluate.run_retrieval([row], searcher, k=5)[0]
    assert scored["rank"] == 2
    assert evaluate.summarize_retrieval([scored])["overall"]["mrr"] == 0.5


def test_found_counts_how_many_expected_pages_were_retrieved(searcher):
    row = ret_row("G001", "net interest margin", [(D26, 1), (D25, 1), (D26, 4)])
    top2 = evaluate.run_retrieval([row], searcher, k=2)[0]
    assert top2["top"] == ["FY2025 p.1", "FY2026 p.1"]
    assert top2["expected"] == 3 and top2["found"] == 2                 # two of the three expected pages made the top 2
    assert evaluate.run_retrieval([row], searcher, k=1)[0]["found"] == 1


def test_abstain_and_out_of_scope_questions_are_never_scored_for_retrieval(searcher):
    pages = [{"doc_id": D26, "pdf_page": 1}]
    rows = [make_row(id="G001", category="abstain", must_abstain=True, expected_pages=pages),
            make_row(id="G002", category="out_of_scope", expected_pages=pages)]
    assert evaluate.run_retrieval(rows, searcher) == []


def test_retrieval_command_output_and_exit_codes(searcher, workdir_free, capsys):
    path = write_golden(workdir_free / "eval/r.jsonl", [
        ret_row("G001", "What was the net interest margin in FY2026?", [(D26, 1)]),
        ret_row("G002", "What was the net interest margin in FY2026?", [(D25, 3)], verified=False),
    ])
    assert evaluate.main(["retrieval", "--file", str(path), "--embedder", "stub", "--k", "5"]) == 0
    out = capsys.readouterr().out
    assert "G001 HIT  rank 1" in out and "G002 MISS" in out and "not in top 5" in out
    assert "got: FY2026 p.1" in out
    assert "Overall: 1/2 questions" in out and "hit rate 50%" in out and "numeric_lookup" in out
    assert "(unverified)" in out and "1 of these questions are not verified" in out


def test_retrieval_command_with_nothing_to_score_or_a_bad_file(searcher, workdir_free, capsys):
    nothing = write_golden(workdir_free / "eval/n.jsonl", [make_row(id="G001", expected_pages=[], verified=False)])
    assert evaluate.main(["retrieval", "--file", str(nothing), "--embedder", "stub"]) == 1
    assert "No questions with expected pages" in capsys.readouterr().out
    assert evaluate.main(["retrieval", "--file", str(workdir_free / "missing.jsonl"), "--embedder", "stub"]) == 1


@pytest.fixture()
def workdir_free(tmp_path):
    return tmp_path
