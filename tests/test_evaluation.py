import sqlite3

from evaluation.evaluate import (
    evaluate_prediction,
    execute_sql,
    execution_match,
)


def test_official_result_set_comparison():
    assert execution_match([(1,), (2,)], [(2,), (1,)])
    assert execution_match([(1,), (1,)], [(1,)])
    assert not execution_match([(1,)], [(2,)])
    assert execution_match([], [])


def create_database(path):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE sales (amount INTEGER)")
        conn.executemany(
            "INSERT INTO sales VALUES (?)",
            [(10,), (20,), (30,)],
        )


def test_sql_execution(tmp_path):
    db = tmp_path / "test.sqlite"
    create_database(db)

    result = execute_sql(db, "SELECT SUM(amount) AS total FROM sales")

    assert result["status"] == "success"
    assert result["columns"] == ["total"]
    assert result["rows"] == [(60,)]


def test_write_protection(tmp_path):
    db = tmp_path / "test.sqlite"
    create_database(db)

    assert execute_sql(db, "DELETE FROM sales")["status"] == "error"
    assert execute_sql(db, "ATTACH DATABASE ':memory:' AS other")["status"] == "error"

    assert execute_sql(db, "SELECT COUNT(*) FROM sales")["rows"] == [(3,)]


def test_query_timeout(tmp_path):
    db = tmp_path / "test.sqlite"
    create_database(db)

    sql = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT SUM(x) FROM n"

    assert execute_sql(db, sql, timeout=0.01)["status"] == "timeout"


def test_prediction_scoring(tmp_path):
    db = tmp_path / "test.sqlite"
    create_database(db)

    record = {
        "question_id": 1,
        "db_id": "test",
        "difficulty": "simple",
        "SQL": "SELECT SUM(amount) FROM sales",
    }

    correct = evaluate_prediction(record, "SELECT 60", db)

    incorrect = evaluate_prediction(record, "SELECT 50", db)

    assert correct["correct"] is True
    assert incorrect["correct"] is False
    assert incorrect["status"] == "success"


def test_reference_failure(tmp_path):
    db = tmp_path / "test.sqlite"
    create_database(db)

    record = {
        "question_id": 1,
        "db_id": "test",
        "difficulty": "simple",
        "SQL": "SELECT missing FROM sales",
    }

    result = evaluate_prediction(record, "SELECT 1", db)

    assert result["status"] == "reference_error"
    assert result["correct"] is None
