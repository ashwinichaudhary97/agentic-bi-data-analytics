import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from src.agent import run_agent

HISTORY_LIMIT = 5
DEFAULT_SESSION_PATH = Path("data/cache/sessions.sqlite3")


class SessionStore:
    def __init__(self, path=DEFAULT_SESSION_PATH):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with closing(self.connect()) as connection, connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    db_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    FOREIGN KEY (session_id)
                        REFERENCES sessions(session_id)
                        ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_turns_session
                    ON turns(session_id, id);
            """)

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=10)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def create_session(self, db_id):
        if not db_id.strip():
            raise ValueError("Database ID must not be empty")

        session_id = uuid4().hex

        with closing(self.connect()) as connection, connection:
            connection.execute(
                "INSERT INTO sessions VALUES (?, ?)",
                (session_id, db_id),
            )

        return session_id

    @staticmethod
    def validate_session(connection, session_id, db_id):
        row = connection.execute(
            "SELECT db_id FROM sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()

        if row is None or row[0] != db_id:
            raise ValueError("Unknown session or database mismatch")

    def history(self, session_id, db_id):
        with closing(self.connect()) as connection:
            self.validate_session(connection, session_id, db_id)

            rows = connection.execute(
                """
                SELECT question, answer
                FROM turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, HISTORY_LIMIT),
            ).fetchall()

        return [{"question": question, "answer": answer} for question, answer in reversed(rows)]

    def save_turn(self, session_id, db_id, question, answer):
        with closing(self.connect()) as connection, connection:
            self.validate_session(connection, session_id, db_id)

            connection.execute(
                """
                INSERT INTO turns(session_id, question, answer)
                VALUES (?, ?, ?)
                """,
                (session_id, question, answer),
            )

            connection.execute(
                """
                DELETE FROM turns
                WHERE session_id = ?
                AND id NOT IN (
                    SELECT id FROM turns
                    WHERE session_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                """,
                (session_id, session_id, HISTORY_LIMIT),
            )

    def clear(self, session_id, db_id):
        with closing(self.connect()) as connection, connection:
            self.validate_session(connection, session_id, db_id)

            connection.execute(
                "DELETE FROM turns WHERE session_id = ?",
                (session_id,),
            )


def run_session_turn(graph, store, session_id, question, db_id):
    history = store.history(session_id, db_id)

    # Retain conversational context, not previous executable evidence.
    context = [
        {
            "question": turn["question"][:2000],
            "answer": turn["answer"][:4000],
        }
        for turn in history
    ]

    state = run_agent(
        graph,
        question,
        db_id,
        history=context,
    )

    reason = state["termination_reason"]

    if reason == "completed":
        if not (state.get("verification") or {}).get("verified"):
            raise ValueError("Persistent sessions require verified answers")

        store.save_turn(session_id, db_id, question, state["answer"])

    elif reason == "insufficient_evidence":
        store.save_turn(session_id, db_id, question, state["answer"])

    return state
