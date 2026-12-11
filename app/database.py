"""SQLite persistence layer for screened candidate evaluations and agent logs."""

import json
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "hirecopilot.db"


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Return a SQLite connection configured with dict-like row access."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DB_PATH) -> None:
    """Create the candidate_screenings table if it does not already exist."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS candidate_screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_name TEXT NOT NULL,
                role_title TEXT NOT NULL,
                match_score INTEGER NOT NULL,
                decision TEXT NOT NULL,
                matched_skills TEXT NOT NULL,
                missing_skills TEXT NOT NULL,
                summary TEXT NOT NULL,
                interview_questions TEXT NOT NULL,
                rag_evidence TEXT NOT NULL,
                llm_mode TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def save_screening(record: dict[str, Any], db_path: Path = DB_PATH) -> int:
    """Persist one agent screening result and return the inserted row ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO candidate_screenings (
                candidate_name,
                role_title,
                match_score,
                decision,
                matched_skills,
                missing_skills,
                summary,
                interview_questions,
                rag_evidence,
                llm_mode
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["candidate_name"],
                record["role_title"],
                int(record["match_score"]),
                record["decision"],
                json.dumps(record["matched_skills"]),
                json.dumps(record["missing_skills"]),
                record["summary"],
                json.dumps(record["interview_questions"]),
                json.dumps(record["rag_evidence"]),
                record["llm_mode"],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def _deserialize_row(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "candidate_name": row["candidate_name"],
        "role_title": row["role_title"],
        "match_score": row["match_score"],
        "decision": row["decision"],
        "matched_skills": json.loads(row["matched_skills"]),
        "missing_skills": json.loads(row["missing_skills"]),
        "summary": row["summary"],
        "interview_questions": json.loads(row["interview_questions"]),
        "rag_evidence": json.loads(row["rag_evidence"]),
        "llm_mode": row["llm_mode"],
        "created_at": row["created_at"],
    }


def list_screenings(limit: int = 20, db_path: Path = DB_PATH) -> list[dict[str, Any]]:
    """Fetch recent candidate screenings ordered newest first."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM candidate_screenings ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [_deserialize_row(r) for r in rows]
