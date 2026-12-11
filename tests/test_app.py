"""Tests for app.py (the chat page), using Streamlit's AppTest. No index, key or network is needed. Run with: pytest -v"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import ask
import chatlog

APP = str(Path(__file__).resolve().parent.parent / "app.py")


def make_source(citation="FY2026 p.1", text="Net interest margin was 3.34 per cent for the year."):
    return ask.Source(citation=citation, header=f"HDFC Bank | {citation}", section="Financial Statements", heading="",
                      chunk_type="text", found_by=["bm25", "dense"], dense_score=0.62, keyword_score=4.1,
                      text=text, matched_text=text)


def make_answer(text="NIM was 3.34 per cent [FY2026 p.1].", outcome=ask.ANSWERED, **kw):
    fields = dict(question="q", text=text, outcome=outcome, cited=[(2026, 1)], sources=[make_source()],
                  usage={"input_tokens": 2000, "output_tokens": 40, "cost_usd": 0.00023},
                  timings={"embed": 0.01, "search": 0.05, "llm": 1.2, "total": 1.3}, model="claude-haiku-5-5",
                  filters={"fiscal_year": [2026]}, log_id=None)
    fields.update(kw)
    return ask.Answer(**fields)


class FakeAsker:
    """Stands in for ask.Asker."""

    def __init__(self, answer=None, log_path=None, spend=(0.0123, 0.50), years=(2025, 2026)):
        self.calls, self.answer, self.log_path = [], answer or make_answer(), log_path
        self._spend, self._years = spend, list(years)

    def ask(self, question, session_id=None, fiscal_years=None):
        self.calls.append({"question": question, "session_id": session_id, "fiscal_years": fiscal_years})
        return self.answer

    def available_years(self):
        return self._years

    def spend(self):
        if isinstance(self._spend, Exception):
            raise self._spend
        return self._spend


def run_page(fake) -> AppTest:
    st_cache_clear()
    at = AppTest.from_file(APP, default_timeout=15)
    at.session_state["asker_override"] = fake
    return at.run()


def st_cache_clear():
    import streamlit as st
    st.cache_resource.clear()


def texts(elements):
    return [e.value for e in elements]


def ask_in_page(at, question):
    at.chat_input[0].set_value(question).run()
    return at


# =========================================================================== #
# First view
# =========================================================================== #
def test_first_view_shows_title_sidebar_examples_and_spend():
    at = run_page(FakeAsker())
    assert not at.exception and not at.error
    assert at.title[0].value == "HDFC Bank annual report analyst"
    assert any("not investment advice" in c.value for c in at.sidebar.caption)
    assert at.sidebar.multiselect[0].options == ["FY2025", "FY2026"] and at.sidebar.multiselect[0].value == []
    assert any("Spent so far: $0.0123 of $0.50" in w.value.replace("\\", "") for w in at.sidebar.markdown)
    assert [b.label for b in at.button if b.label in ask_examples()] == ask_examples()
    assert at.chat_input[0].placeholder.startswith("Ask about")
    assert any("FY2025 to FY2026" in c.value for c in at.caption)


def ask_examples():
    return [
        "What was the net interest margin in FY2026?",
        "How did the gross NPA ratio change from FY2023 to FY2026?",
        "What does the FY2026 report say about generative AI?",
    ]


def test_spend_problems_are_shown_instead_of_crashing():
    at = run_page(FakeAsker(spend=RuntimeError("spend.json is unreadable")))
    assert not at.exception and any("unreadable" in w.value for w in at.sidebar.warning)


# =========================================================================== #
# Asking questions
# =========================================================================== #
def test_a_question_is_asked_once_and_the_answer_is_shown_with_its_pages():
    fake = FakeAsker()
    at = ask_in_page(run_page(fake), "What was the NIM?")
    assert not at.exception and len(fake.calls) == 1
    assert fake.calls[0]["question"] == "What was the NIM?" and fake.calls[0]["fiscal_years"] is None
    assert isinstance(fake.calls[0]["session_id"], str) and fake.calls[0]["session_id"]
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assert "What was the NIM?" in texts(at.chat_message[0].markdown)
    assert "NIM was 3.34 per cent [FY2026 p.1]." in texts(at.chat_message[1].markdown)
    assert any("Pages cited: FY2026 p.1" in c.value for c in at.chat_message[1].caption)
    assert not [b for b in at.button if b.label in ask_examples()]            # examples disappear once chatting


def test_the_details_panel_explains_how_the_answer_was_made():
    at = ask_in_page(run_page(FakeAsker()), "What was the NIM?")
    panel = at.chat_message[1].expander[0]
    assert panel.label == "How this was answered"
    body = " ".join(texts(panel.markdown))
    assert "Result:** answered" in body and "Fiscal-year filter:** FY2026" in body
    assert "FY2026 p.1" in body and "Financial Statements" in body and "found by bm25 + dense" in body
    assert "similarity 0.62" in body and "keyword score 4.1" in body
    assert "2000 tokens in, 40 out" in body and "0.00023" in body and "1.3 s in total" in body
    assert "Net interest margin was 3.34 per cent for the year." in texts(panel.text)


def test_long_passages_are_cut_in_the_preview():
    long_text = "word " * 400
    at = ask_in_page(run_page(FakeAsker(make_answer(sources=[make_source(text=long_text)]))), "q")
    preview = at.chat_message[1].expander[0].text[0].value
    assert preview.endswith("...") and len(preview) == 703


def test_selected_fiscal_years_are_passed_to_the_asker():
    fake = FakeAsker()
    at = run_page(fake)
    at.sidebar.multiselect[0].set_value([2026]).run()
    ask_in_page(at, "net interest margin")
    assert fake.calls[0]["fiscal_years"] == [2026]


def test_two_questions_keep_the_conversation_and_the_same_session():
    fake = FakeAsker()
    at = ask_in_page(ask_in_page(run_page(fake), "first question"), "second question")
    assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]
    assert [c["question"] for c in fake.calls] == ["first question", "second question"]
    assert fake.calls[0]["session_id"] == fake.calls[1]["session_id"]


def test_clicking_an_example_asks_it():
    fake = FakeAsker()
    at = run_page(fake)
    next(b for b in at.button if b.label == ask_examples()[1]).click().run()
    assert [c["question"] for c in fake.calls] == [ask_examples()[1]]
    assert len(at.chat_message) == 2


def test_new_chat_clears_the_conversation_and_brings_back_the_examples():
    at = ask_in_page(run_page(FakeAsker()), "q")
    next(b for b in at.sidebar.button if b.label == "New chat").click().run()
    assert len(at.chat_message) == 0
    assert [b.label for b in at.button if b.label in ask_examples()] == ask_examples()


# =========================================================================== #
# Different outcomes
# =========================================================================== #
@pytest.mark.parametrize("outcome, element", [
    (ask.BUDGET, "error"), (ask.ERROR, "error"), (ask.DECLINED, "info"), (ask.NO_EVIDENCE, "info"),
])
def test_each_outcome_is_shown_in_the_right_style(outcome, element):
    answer = make_answer(text=f"message for {outcome}", outcome=outcome, cited=[], sources=[])
    at = ask_in_page(run_page(FakeAsker(answer)), "q")
    shown = getattr(at.chat_message[1], element)
    assert [e.value for e in shown] == [f"message for {outcome}"]
    assert not any("Pages cited" in c.value for c in at.chat_message[1].caption)


def test_an_abstention_is_shown_as_normal_text_with_its_note():
    answer = make_answer(text="I couldn't find this in the reports: FY2031 is not covered.", outcome=ask.ABSTAINED, cited=[])
    at = ask_in_page(run_page(FakeAsker(answer)), "q")
    assert "I couldn't find this in the reports: FY2031 is not covered." in texts(at.chat_message[1].markdown)
    assert not at.error


def test_warnings_from_the_automatic_checks_are_shown():
    answer = make_answer(flags=["ungrounded_number"], warnings=["These figures could not be matched: 3.51."])
    at = ask_in_page(run_page(FakeAsker(answer)), "q")
    assert [w.value for w in at.chat_message[1].warning] == ["These figures could not be matched: 3.51."]
    assert "flags: ungrounded_number" in " ".join(texts(at.chat_message[1].expander[0].markdown))


def test_dollar_signs_are_escaped_so_they_are_not_read_as_maths():
    answer = make_answer(text="Revenue was $5 million and $7 million.")
    at = ask_in_page(run_page(FakeAsker(answer)), "Is $5 enough?")
    assert "Revenue was \\$5 million and \\$7 million." in texts(at.chat_message[1].markdown)
    assert "Is \\$5 enough?" in texts(at.chat_message[0].markdown)


def test_a_logging_note_is_shown_in_the_details():
    at = ask_in_page(run_page(FakeAsker(make_answer(log_error="spend was not recorded: disk full"))), "q")
    assert any("spend was not recorded" in c.value for c in at.chat_message[1].expander[0].caption)


# =========================================================================== #
# Thumbs
# =========================================================================== #
def test_thumbs_buttons_store_a_rating_in_the_chat_log(tmp_path):
    db = tmp_path / "chat.db"
    log_id = chatlog.log_turn(db, session_id="s", turn=1, question="q", answer="a", outcome="answered")
    fake = FakeAsker(make_answer(log_id=log_id), log_path=db)
    at = ask_in_page(run_page(fake), "q")
    labels = [b.label for b in at.chat_message[1].button]
    assert labels == ["\U0001F44D", "\U0001F44E"]
    at.chat_message[1].button[1].click().run()
    assert chatlog.fetch_turns(db)[0]["rating"] == -1
    assert any("Thanks for the feedback" in c.value for c in at.chat_message[1].caption)
    assert not at.chat_message[1].button                                       # cannot rate twice


def test_thumbs_up_is_stored_as_plus_one(tmp_path):
    db = tmp_path / "chat.db"
    log_id = chatlog.log_turn(db, session_id="s", turn=1, question="q", answer="a", outcome="answered")
    at = ask_in_page(run_page(FakeAsker(make_answer(log_id=log_id), log_path=db)), "q")
    at.chat_message[1].button[0].click().run()
    assert chatlog.fetch_turns(db)[0]["rating"] == 1


def test_no_thumbs_when_the_turn_was_not_logged(tmp_path):
    at = ask_in_page(run_page(FakeAsker(make_answer(log_id=None), log_path=tmp_path / "chat.db")), "q")
    assert not at.chat_message[1].button
    at2 = ask_in_page(run_page(FakeAsker(make_answer(log_id=5), log_path=None)), "q")
    assert not at2.chat_message[1].button


# =========================================================================== #
# Setup problems
# =========================================================================== #
def test_a_setup_problem_is_explained_and_the_page_does_not_crash(monkeypatch):
    def broken():
        raise ask.SetupError("There is no search index yet. Run:  python src/indexer.py build")

    monkeypatch.setattr(ask, "build_asker", broken)
    st_cache_clear()
    at = AppTest.from_file(APP, default_timeout=15).run()
    assert not at.exception
    assert [e.value for e in at.error] == ["Setup problem: There is no search index yet. Run:  python src/indexer.py build"]
    assert len(at.chat_input) == 0
