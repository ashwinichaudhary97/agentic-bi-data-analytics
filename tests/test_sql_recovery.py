import sqlite3

from evaluation.evaluate import execute_sql
from evaluation.sql_recovery import recover_sql, repair_prompt


def make_database(path):
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE sales (amount INTEGER)")
        conn.executemany(
            "INSERT INTO sales VALUES (?)",
            [(10,), (20,), (30,)],
        )


def test_success_does_not_call_repair(tmp_path):
    db = tmp_path / "test.sqlite"
    make_database(db)

    result = recover_sql(
        "SELECT SUM(amount) FROM sales",
        lambda sql: execute_sql(db, sql),
        lambda *_: (_ for _ in ()).throw(AssertionError("Repair should not be called")),
    )

    assert result["termination"] == "executed"
    assert result["repairs"] == 0


def test_sql_error_can_be_repaired(tmp_path):
    db = tmp_path / "test.sqlite"
    make_database(db)

    result = recover_sql(
        "SELECT SUM(missing) FROM sales",
        lambda sql: execute_sql(db, sql),
        lambda *_: "SELECT SUM(amount) FROM sales",
    )

    assert result["termination"] == "executed"
    assert result["repairs"] == 1
    assert result["predicted_sql"] == "SELECT SUM(amount) FROM sales"


def test_repair_budget_is_bounded():
    calls = []

    def repair(sql, error):
        calls.append(sql)
        return f"SELECT missing_{len(calls)}"

    result = recover_sql(
        "SELECT missing_0",
        lambda _: {"status": "error", "error": "no such column"},
        repair,
    )

    assert len(calls) == 2
    assert result["termination"] == "repair_limit"


def test_security_failure_is_not_repaired():
    result = recover_sql(
        "DELETE FROM sales",
        lambda _: {"status": "error", "error": "not authorized"},
        lambda *_: (_ for _ in ()).throw(AssertionError("Security failure must not be repaired")),
    )

    assert result["termination"] == "blocked"


def test_repair_prompt_excludes_reference_sql():
    record = {
        "question": "How many sales?",
        "evidence": "Count sales rows",
        "SQL": "SELECT secret_reference FROM gold",
    }

    prompt = repair_prompt(
        record,
        'Table "sales": "amount" INTEGER',
        "SELECT missing FROM sales",
        "no such column: missing",
    )

    assert "secret_reference" not in prompt
    assert "SELECT missing FROM sales" in prompt
    assert "no such column" in prompt


def test_unchanged_correction_counts_as_request():
    result = recover_sql(
        "SELECT missing",
        lambda _: {"status": "error", "error": "no such column"},
        lambda *_: "SELECT missing",
    )

    assert result["termination"] == "no_change"
    assert result["repairs"] == 0
    assert result["repair_requests"] == 1
