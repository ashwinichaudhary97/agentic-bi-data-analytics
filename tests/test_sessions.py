import pytest

from src.sessions import SessionStore


def test_session_persistence_and_isolation(tmp_path):
    path = tmp_path / "sessions.sqlite3"
    store = SessionStore(path)

    first = store.create_session("olist")
    second = store.create_session("olist")

    for index in range(7):
        store.save_turn(
            first,
            "olist",
            f"Question {index}",
            f"Answer {index}",
        )

    reopened = SessionStore(path)
    history = reopened.history(first, "olist")

    assert len(history) == 5
    assert history[0]["question"] == "Question 2"
    assert history[-1]["answer"] == "Answer 6"

    assert reopened.history(second, "olist") == []

    with pytest.raises(ValueError):
        reopened.history(first, "different_database")

    reopened.clear(first, "olist")
    assert reopened.history(first, "olist") == []
