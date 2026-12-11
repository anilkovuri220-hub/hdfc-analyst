"""
chatlog.py - record every question and answer in one SQLite file (logs/chat.db).

One row per turn: what was asked, what was answered, which pages were used, which guardrail flags
fired, tokens and cost, and the time spent in each stage. Ratings (thumbs up/down) are added later.
The file is local, kept out of git, and is the raw material for report.py and for evaluating real chats.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path("logs/chat.db")

COLUMNS = (
    "ts", "session_id", "turn", "question", "answer", "outcome", "model", "config_version",
    "filters", "retrieved", "cited", "flags", "ungrounded",
    "input_tokens", "output_tokens", "cost_usd",
    "t_embed", "t_search", "t_llm", "t_total",
    "rating", "feedback",
)
JSON_COLUMNS = {"filters", "retrieved", "cited", "flags", "ungrounded"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    session_id TEXT NOT NULL,
    turn INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    outcome TEXT NOT NULL,
    model TEXT,
    config_version TEXT,
    filters TEXT,
    retrieved TEXT,
    cited TEXT,
    flags TEXT,
    ungrounded TEXT,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    t_embed REAL DEFAULT 0,
    t_search REAL DEFAULT 0,
    t_llm REAL DEFAULT 0,
    t_total REAL DEFAULT 0,
    rating INTEGER,
    feedback TEXT
)
"""


def _connect(path: Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute(SCHEMA)
    return conn


def log_turn(path: Path = DB_PATH, **fields) -> int:
    """Insert one turn and return its id. Unknown fields are an error, so typos cannot hide."""
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown chat log fields: {sorted(unknown)}")
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
    for name in JSON_COLUMNS & row.keys():
        row[name] = json.dumps(row[name], ensure_ascii=False)
    columns = list(row)
    with closing(_connect(path)) as conn, conn:
        cursor = conn.execute(
            f"INSERT INTO chat_turns ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
            [row[c] for c in columns],
        )
        return int(cursor.lastrowid)


def set_rating(path: Path, turn_id: int, rating: int, feedback: str = "") -> bool:
    """Store a thumbs rating (1 = up, -1 = down) for a logged turn. Returns False if the id is unknown."""
    if rating not in (1, -1):
        raise ValueError("rating must be 1 (thumbs up) or -1 (thumbs down)")
    with closing(_connect(path)) as conn, conn:
        cursor = conn.execute("UPDATE chat_turns SET rating = ?, feedback = ? WHERE id = ?", (rating, feedback, turn_id))
        return cursor.rowcount == 1


def fetch_turns(path: Path = DB_PATH, limit: int | None = None) -> list[dict]:
    """All turns, oldest first (or the most recent `limit`, still oldest first)."""
    if not Path(path).exists():
        return []
    with closing(_connect(path)) as conn:
        rows = conn.execute("SELECT * FROM chat_turns ORDER BY id").fetchall()
    turns = []
    for row in rows:
        turn = dict(row)
        for name in JSON_COLUMNS:
            if turn.get(name) is not None:
                turn[name] = json.loads(turn[name])
        turns.append(turn)
    return turns[-limit:] if limit else turns
