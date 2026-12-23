"""SQLite log of every query, shown in the Evaluation Log tab."""
import sqlite3
from contextlib import closing
from datetime import datetime

from . import config, scoring
from .pipeline import Answer


def _connect() -> sqlite3.Connection:
    config.LOG_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(config.LOG_DB, timeout=10)
    db.execute("""CREATE TABLE IF NOT EXISTS queries (
        id INTEGER PRIMARY KEY, at TEXT, origin TEXT, question TEXT, status TEXT,
        accuracy REAL, relevance REAL, groundedness REAL, latency_s REAL, citations TEXT)""")
    return db


def record(answer: Answer, origin: str = "ui") -> None:
    case = scoring.case_for(answer.question)  # accuracy needs ground truth
    accuracy = scoring.score(case, answer)["accuracy"] if case else None
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO queries (at, origin, question, status, accuracy, relevance, groundedness, "
            "latency_s, citations) VALUES (?,?,?,?,?,?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), origin, answer.question,
             answer.result.status, accuracy, answer.relevance, answer.result.groundedness,
             round(answer.total_s, 2), ", ".join(c.chunk_id for c in answer.result.claims)))


def recent(limit: int = 200, origin: str | None = None) -> list[dict]:
    """Newest first. Pass `origin` to see only one visitor's queries."""
    sql, args = "SELECT * FROM queries", []
    if origin is not None:
        sql, args = sql + " WHERE origin = ?", [origin]
    with closing(_connect()) as db:
        db.row_factory = sqlite3.Row
        return [dict(r) for r in db.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit))]
