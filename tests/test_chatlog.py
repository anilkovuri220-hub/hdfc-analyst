"""Tests for src/chatlog.py. Run with:  pytest -v"""

import sqlite3

import pytest

import chatlog


def turn(**over):
    base = dict(session_id="s1", turn=1, question="What was the NIM?", answer="3.34 per cent [FY2026 p.16]",
                outcome="answered", model="claude-haiku-5-5", config_version="abc123")
    base.update(over)
    return base


def test_log_and_fetch_round_trip_with_json_fields_and_unicode(tmp_path):
    db = tmp_path / "logs" / "chat.db"
    turn_id = chatlog.log_turn(
        db, **turn(answer="Deposits \u20b9 31,05,250.5 crore", filters={"fiscal_year": [2026]},
                   retrieved=[{"citation": "FY2026 p.248", "score": 0.03}], cited=[[2026, 248]],
                   flags=["no_citation"], ungrounded=["3.5"], input_tokens=1200, output_tokens=80,
                   cost_usd=0.00016, t_embed=0.01, t_search=0.05, t_llm=1.2, t_total=1.3))
    assert turn_id == 1
    row = chatlog.fetch_turns(db)[0]
    assert row["answer"] == "Deposits \u20b9 31,05,250.5 crore" and row["id"] == 1
    assert row["filters"] == {"fiscal_year": [2026]} and row["retrieved"][0]["citation"] == "FY2026 p.248"
    assert row["cited"] == [[2026, 248]] and row["flags"] == ["no_citation"] and row["ungrounded"] == ["3.5"]
    assert row["input_tokens"] == 1200 and row["cost_usd"] == pytest.approx(0.00016) and row["t_llm"] == 1.2
    assert row["rating"] is None and row["ts"].endswith("+00:00")


def test_ids_increase_and_order_is_oldest_first(tmp_path):
    db = tmp_path / "chat.db"
    ids = [chatlog.log_turn(db, **turn(turn=i, question=f"q{i}")) for i in range(1, 4)]
    assert ids == [1, 2, 3]
    assert [t["question"] for t in chatlog.fetch_turns(db)] == ["q1", "q2", "q3"]
    assert [t["question"] for t in chatlog.fetch_turns(db, limit=2)] == ["q2", "q3"]


def test_unlogged_json_fields_stay_empty_and_defaults_apply(tmp_path):
    db = tmp_path / "chat.db"
    chatlog.log_turn(db, **turn())
    row = chatlog.fetch_turns(db)[0]
    assert row["flags"] is None and row["input_tokens"] == 0 and row["cost_usd"] == 0 and row["feedback"] is None


def test_unknown_field_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="colour"):
        chatlog.log_turn(tmp_path / "chat.db", **turn(colour="red"))


def test_missing_required_fields_are_rejected_by_the_database(tmp_path):
    with pytest.raises(sqlite3.IntegrityError):
        chatlog.log_turn(tmp_path / "chat.db", session_id="s1", turn=1, answer="x", outcome="answered")


def test_rating_can_be_set_changed_and_validated(tmp_path):
    db = tmp_path / "chat.db"
    turn_id = chatlog.log_turn(db, **turn())
    assert chatlog.set_rating(db, turn_id, -1, "wrong page") is True
    row = chatlog.fetch_turns(db)[0]
    assert row["rating"] == -1 and row["feedback"] == "wrong page"
    chatlog.set_rating(db, turn_id, 1)
    assert chatlog.fetch_turns(db)[0]["rating"] == 1
    assert chatlog.set_rating(db, 999, 1) is False
    with pytest.raises(ValueError, match="rating"):
        chatlog.set_rating(db, turn_id, 5)


def test_fetching_from_a_missing_database_is_empty_and_does_not_create_it(tmp_path):
    assert chatlog.fetch_turns(tmp_path / "nope" / "chat.db") == []
    assert not (tmp_path / "nope").exists()


def test_quotes_and_newlines_in_text_are_stored_safely(tmp_path):
    db = tmp_path / "chat.db"
    nasty = "Robert'); DROP TABLE chat_turns;--\nsecond line \"quoted\""
    chatlog.log_turn(db, **turn(question=nasty))
    chatlog.log_turn(db, **turn(question="after"))
    assert [t["question"] for t in chatlog.fetch_turns(db)] == [nasty, "after"]
