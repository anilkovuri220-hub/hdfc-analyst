"""End-to-end test: synthetic PDFs -> parse -> chunk -> index -> ask, through the same commands you run.
Only the embedding model (a stand-in) and the Claude call (a fake) are replaced. Run with: pytest -v"""

from types import SimpleNamespace

import pymupdf
import pytest

import ask
import chatlog
import chunker
import indexer
import parse
import search

FY26, FY25 = "HDFCBANK_FY2026_annual_report", "HDFCBANK_FY2025_annual_report"


def write_report(path, year_label, nim, pages=6):
    """A small report: running header, page-number footer, and a distinctive fact on page 3."""
    doc = pymupdf.open()
    topics = ["lending", "deposits", "branches", "technology", "risk", "people"]
    for i in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((50, 40), f"Integrated Annual Report {year_label}", fontsize=9)
        page.insert_text((300, 820), str(i + 4), fontsize=9)
        y = 100
        if i == 3:
            for line in (f"Net interest margin was {nim} per cent for the year.",
                         "NIM improved on a lower cost of funds across the loan book."):
                page.insert_text((50, y), line, fontsize=10)
                y += 18
        for j in range(5):
            page.insert_text((50, y), f"Page {i} line {j}: commentary on {topics[i - 1]} and its outlook for next year.", fontsize=10)
            y += 18
    doc.save(path)
    doc.close()


class FakeClient:
    def __init__(self, text):
        self.calls, self.text = [], text
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=1800, output_tokens=30), stop_reason="end_turn")


@pytest.fixture()
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for name in ("ANTHROPIC_API_KEY", "LLM_BUDGET_USD", "EMBED_MODEL"):
        monkeypatch.setenv(name, "placeholder")
        monkeypatch.delenv(name)                           # restored (removed) when the test ends
    monkeypatch.setenv("EMBED_MODEL", "stub")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    (tmp_path / "data/raw").mkdir(parents=True)
    write_report(tmp_path / f"data/raw/{FY26}.pdf", "2025-26", "3.34")
    write_report(tmp_path / f"data/raw/{FY25}.pdf", "2024-25", "3.4")
    return tmp_path


def run_pipeline(capsys):
    assert parse.main(["parse", "data/raw"]) == 0
    assert chunker.main(["chunk"]) == 0
    assert indexer.main(["build", "--embedder", "stub"]) == 0
    return capsys.readouterr().out


def test_pdfs_become_a_cited_answer_through_every_stage(project, capsys):
    out = run_pipeline(capsys)
    assert "printed page number = pdf page + 4" in out and "right file" not in out and "identical" not in out

    asker = ask.build_asker()                              # reads the env, loads the real index, builds the real SDK client
    assert type(asker.client).__name__ == "Anthropic" and asker.available_years() == [2025, 2026]
    asker.client = FakeClient("NIM was 3.34 per cent [FY2026 p.3].")
    answer = asker.ask("What was the net interest margin in FY2026?")

    assert answer.outcome == ask.ANSWERED and answer.flags == [] and answer.cited == [(2026, 3)]
    assert answer.filters == {"fiscal_year": [2026]} and answer.sources[0].citation == "FY2026 p.3"
    assert all(s.citation.startswith("FY2026") for s in answer.sources)

    # the page that was cited really contains the number, and the header and footer were stripped from it
    page3 = next(r for r in parse.load_pages(FY26) if r["pdf_page"] == 3)
    assert "3.34 per cent" in page3["text"] and "Integrated Annual Report" not in page3["text"]
    assert page3["printed_page"] == "7" and "Integrated Annual Report 2025-26" in page3["removed_lines"]

    # the model was shown that page's text, labelled with its page
    prompt = asker.client.calls[0]["messages"][0]["content"]
    assert "[FY2026 p.3] HDFC Bank | FY2026 Annual Report | p.3" in prompt and "Net interest margin was 3.34 per cent" in prompt
    assert "3.4 per cent" not in prompt                    # the FY2025 figure was filtered out

    row = chatlog.fetch_turns(project / "logs/chat.db")[0]
    assert row["outcome"] == "answered" and row["cited"] == [[2026, 3]] and row["cost_usd"] > 0
    assert asker.ledger.total() == pytest.approx(row["cost_usd"])


def test_each_year_gets_its_own_figure_and_page(project, capsys):
    run_pipeline(capsys)
    asker = ask.build_asker()
    asker.client = FakeClient("NIM was 3.4 per cent [FY2025 p.3].")
    answer = asker.ask("What was the net interest margin in FY2025?")
    assert answer.flags == [] and answer.sources[0].citation == "FY2025 p.3"
    wrong_year = FakeClient("NIM was 3.34 per cent [FY2026 p.3].")            # a model answering from the wrong report
    asker.client = wrong_year
    mismatch = asker.ask("What was the net interest margin in FY2025?")
    assert "invalid_citation" in mismatch.flags and "ungrounded_number" in mismatch.flags


def test_the_command_line_runs_the_same_chain(project, capsys):
    run_pipeline(capsys)
    asker = ask.build_asker()
    asker.client = FakeClient("NIM was 3.34 per cent [FY2026 p.3].")
    assert search.main(["net interest margin", "--embedder", "stub", "--year", "2026", "--top", "1"]) == 0
    assert "1. FY2026 p.3" in capsys.readouterr().out
    assert ask.main(["What was the net interest margin in FY2026?"], asker=asker) == 0
    out = capsys.readouterr().out
    assert out.startswith("NIM was 3.34 per cent [FY2026 p.3].") and "Pages searched: FY2026" in out
    assert "[answered;" in out and "spent $" in out


def test_asking_before_building_the_index_gives_clear_guidance(project):
    parse.main(["parse", "data/raw"])
    chunker.main(["chunk"])
    with pytest.raises(ask.SetupError, match="indexer.py build"):
        ask.build_asker()
