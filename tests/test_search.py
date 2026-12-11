"""Tests for src/search.py. Run with:  pytest -v"""

import numpy as np
import pytest

import embed
import indexer
import search
from helpers import CORPUS, DOC25, DOC26, make_page, write_chunked_corpus
import chunker


# =========================================================================== #
# Fixtures
# =========================================================================== #
@pytest.fixture()
def searcher(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc_ids = write_chunked_corpus(tmp_path / "data/processed")
    indexer.build_index(doc_ids, embed.HashEmbedder())
    return search.load_searcher("stub")


def pages_of(output):
    return [(r.fiscal_year, r.pdf_page) for r in output.results]


# =========================================================================== #
# BM25 and tokenizing
# =========================================================================== #
def test_tokenizer_keeps_numbers_whole():
    assert search.tokenize("NIM was 3.34% and deposits \u20b9 31,05,250.5 crore (p.247)") == \
        ["nim", "was", "3.34", "and", "deposits", "31,05,250.5", "crore", "p.247"]
    assert search.tokenize("FY2026 2025-26") == ["fy2026", "2025", "26"]


def test_bm25_rare_terms_outscore_common_terms_and_mask_zeroes_documents():
    bm = search.BM25(["the bank grew", "the bank shrank", "the bank reported zebra growth"])
    zebra, common = bm.scores("zebra"), bm.scores("bank")
    assert zebra[2] > 0 and zebra[0] == zebra[1] == 0
    assert zebra[2] > common[2]
    masked = bm.scores("bank", mask=np.array([True, False, True]))
    assert masked[1] == 0 and masked[0] > 0


def test_bm25_prefers_shorter_documents_and_handles_empty_corpus():
    bm = search.BM25(["margin", "margin " + "filler " * 40])
    s = bm.scores("margin")
    assert s[0] > s[1] > 0
    assert search.BM25([]).scores("anything").shape == (0,)


def test_top_indices_orders_by_score_then_position_and_respects_valid():
    scores = np.array([0.5, 0.9, 0.5, 0.1], dtype=np.float32)
    valid = np.array([True, True, True, False])
    assert search._top_indices(scores, 3, valid) == [1, 0, 2]
    assert search._top_indices(scores, 0, valid) == []
    assert search._top_indices(scores, 3, np.zeros(4, dtype=bool)) == []


# =========================================================================== #
# What gets found
# =========================================================================== #
def test_question_finds_the_right_pages_and_filter_restricts_the_year(searcher):
    both = searcher.search("net interest margin", top_n=2)
    assert set(pages_of(both)) == {(2026, 1), (2025, 1)}
    only26 = searcher.search("net interest margin", top_n=5, fiscal_year=2026)
    assert pages_of(only26)[0] == (2026, 1) and all(fy == 2026 for fy, _ in pages_of(only26))


def test_exact_abbreviation_is_found_by_keyword_search(searcher):
    out = searcher.search("NIM", top_n=2)
    assert set(pages_of(out)) == {(2026, 1), (2025, 1)}
    assert all("bm25" in r.found_by for r in out.results)


def test_decimal_numbers_match_exactly_and_do_not_blur_into_similar_ones(searcher):
    out = searcher.search("3.34", top_n=1)
    assert pages_of(out) == [(2026, 1)] and "bm25" in out.results[0].found_by
    assert pages_of(searcher.search("3.4", top_n=1)) == [(2025, 1)]


def test_indian_formatted_amounts_match(searcher):
    out = searcher.search("31,05,250.5", top_n=1)
    assert pages_of(out) == [(2026, 3)] and out.results[0].keyword_score > 0


def test_chunk_found_by_both_methods_outranks_one_found_by_one(searcher):
    out = searcher.search("gross NPA ratio 1.24", top_n=5)
    top = out.results[0]
    assert (top.fiscal_year, top.pdf_page) == (2026, 2) and top.found_by == ["bm25", "dense"]
    assert top.score > out.results[1].score


# =========================================================================== #
# Filters
# =========================================================================== #
def test_filters_by_list_document_type_company_and_chunk_type(searcher):
    both = searcher.search("deposits", fiscal_year=[2025, 2026], top_n=10)
    assert {r.fiscal_year for r in both.results} == {2025, 2026}
    assert searcher.search("deposits", doc_id=DOC25, top_n=10).results[0].doc_id == DOC25
    assert searcher.search("deposits", doc_type="annual_report").results
    assert searcher.search("deposits", company="HDFCBANK").results
    assert searcher.search("deposits", chunk_type="table").results == []          # this prose corpus has no table chunks
    assert searcher.search("deposits", chunk_type="text").results


def test_filter_matching_nothing_returns_no_results(searcher):
    assert searcher.search("deposits", fiscal_year=1999).results == []
    assert searcher.search("deposits", company="NOSUCHBANK").results == []
    assert searcher.search("deposits", doc_type="earnings_call").results == []


def test_none_filter_means_no_filter_and_unknown_filter_is_an_error(searcher):
    assert searcher.search("deposits", fiscal_year=None, top_n=10).results
    with pytest.raises(ValueError, match="Unknown filter"):
        searcher.search("deposits", colour="red")


def test_filter_excludes_chunks_from_both_search_methods(searcher):
    out = searcher.search("NIM 3.34 net interest margin", top_n=10, fiscal_year=2025)
    assert all(r.fiscal_year == 2025 for r in out.results)
    assert all((r.fiscal_year, r.pdf_page) != (2026, 1) for r in out.results)


# =========================================================================== #
# Results
# =========================================================================== #
def test_result_carries_parent_text_header_and_citation(searcher):
    r = searcher.search("net interest margin", top_n=1, fiscal_year=2026).results[0]
    assert r.text == CORPUS[(2026, 1)] and r.citation == "FY2026 p.1"
    assert r.header == "HDFC Bank | FY2026 Annual Report | p.1"
    assert r.doc_id == DOC26 and r.company == "HDFCBANK" and r.doc_type == "annual_report"
    assert r.matched_text and r.matched_chunk_ids and r.parent_id.startswith(DOC26)


def test_top_n_is_respected_and_parents_are_unique(searcher):
    out = searcher.search("the bank during the year", top_n=3)
    assert len(out.results) == 3
    ids = [r.parent_id for r in out.results]
    assert len(set(ids)) == 3


def test_several_matching_children_of_one_parent_become_one_result(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = "\n".join(f"Liquidity coverage point {i} explains the liquidity position of the bank in detail." for i in range(14))
    pages = [make_page(1, text), make_page(2, "A completely different page about branch networks and cities.")]
    parents, children = chunker.chunk_document(pages)
    chunker.write_chunks(DOC26, parents, children, tmp_path / "data/processed")
    indexer.build_index([DOC26], embed.HashEmbedder())
    out = search.load_searcher("stub").search("liquidity coverage", top_n=5)
    assert pages_of(out)[0] == (2026, 1)
    top = out.results[0]
    assert len(top.matched_chunk_ids) > 1
    # the model must get the PARENT (wider context), not just the matching child
    assert top.matched_text in top.text and len(top.text) > len(top.matched_text) + 100
    assert "Liquidity coverage point 13" in top.text
    assert len({r.parent_id for r in out.results}) == len(out.results)


def test_relevance_scores_distinguish_a_real_match_from_noise(searcher):
    good = searcher.search("net interest margin", top_n=1).results[0]
    noise = searcher.search("zzqx unrelated gibberish", top_n=1).results[0]
    assert good.keyword_score > 0 and noise.keyword_score == 0
    assert good.dense_score > noise.dense_score and -1.0 <= noise.dense_score <= 1.0


def test_empty_query_returns_nothing(searcher):
    out = searcher.search("   ")
    assert out.results == [] and set(out.timings) >= {"embed", "dense", "bm25", "fuse", "parents", "total"}


def test_timings_are_recorded_for_every_stage(searcher):
    t = searcher.search("net interest margin").timings
    assert set(t) == {"embed", "dense", "bm25", "fuse", "parents", "total"}
    assert all(v >= 0 for v in t.values())
    assert t["total"] >= max(v for k, v in t.items() if k != "total")


def test_timings_really_measure_the_time_spent(searcher):
    import time
    original = searcher.embedder.embed_queries

    def slow(texts):
        time.sleep(0.05)
        return original(texts)

    searcher.embedder.embed_queries = slow
    t = searcher.search("net interest margin").timings
    assert t["embed"] >= 0.05 and t["total"] >= t["embed"]
    assert t["dense"] < 0.05 and t["bm25"] < 0.05            # the delay is attributed to the right stage


def test_search_is_deterministic(searcher):
    first = searcher.search("deposits and CASA ratio", top_n=5)
    second = searcher.search("deposits and CASA ratio", top_n=5)
    assert [(r.parent_id, r.score) for r in first.results] == [(r.parent_id, r.score) for r in second.results]


def test_loading_a_searcher_with_the_wrong_model_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    indexer.build_index(write_chunked_corpus(tmp_path / "data/processed"), embed.HashEmbedder())

    class Other(embed.HashEmbedder):
        name = "other-model"

    with pytest.raises(indexer.IndexMismatchError):
        search.Searcher(indexer.load_index(Other()), Other())


# =========================================================================== #
# Command line
# =========================================================================== #
def test_cli_prints_ranked_citations_snippets_and_timings(searcher, capsys):
    assert search.main(["net interest margin", "--embedder", "stub", "--year", "2026", "--top", "2"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1. FY2026 p.1") and "timings (ms)" in out and "3.34 per cent" in out
    assert "FY2025" not in out


def test_cli_show_parent_and_no_results(searcher, capsys):
    assert search.main(["NIM", "--embedder", "stub", "--top", "1", "--show-parent"]) == 0
    assert "Net interest margin was" in capsys.readouterr().out
    assert search.main(["deposits", "--embedder", "stub", "--year", "1999"]) == 1
    assert "No results" in capsys.readouterr().out


# =========================================================================== #
# Fiscal years named in a question
# =========================================================================== #
@pytest.mark.parametrize("question, expected", [
    ("What was the NIM in FY2026?", [2026]),
    ("What was the NIM in fy26?", [2026]),
    ("What was the NIM in FY 2025?", [2025]),
    ("How did GNPA change from FY2023 to FY2026?", [2023, 2026]),
    ("Results for the financial year 2025-26", [2026]),
    ("Results for 2024-2025 were strong", [2025]),
    ("Compare FY2025 and 2025-26 margins", [2025, 2026]),
    ("What happened in 2026?", []),                          # a bare year is ambiguous
    ("The 2025-30 plan", []),                               # not consecutive years
    ("Tier 2 capital of FY12345", []),                      # not a fiscal-year label
    ("No year here at all", []),
    ("", []),
])
def test_infer_fiscal_years(question, expected):
    assert search.infer_fiscal_years(question) == expected


def test_cli_uses_the_year_in_the_question_as_a_filter(searcher, capsys):
    assert search.main(["What was the net interest margin in FY2026?", "--embedder", "stub", "--top", "5"]) == 0
    out = capsys.readouterr().out
    assert "fiscal year filter taken from the question: [2026]" in out and "FY2025" not in out
    assert out.splitlines()[1].startswith("1. FY2026 p.1")


def test_explicit_year_option_wins_over_the_question(searcher, capsys):
    assert search.main(["net interest margin in FY2026", "--embedder", "stub", "--year", "2025"]) == 0
    out = capsys.readouterr().out
    assert "taken from the question" not in out and "FY2026" not in out
