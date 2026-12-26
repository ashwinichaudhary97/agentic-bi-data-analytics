import sqlite3
from contextlib import closing

from evaluation.sql_baseline import build_prompt, extract_sql, get_schema


def test_schema_extraction(tmp_path):
    db_path = tmp_path / "test.sqlite"

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE customers (id INTEGER, name TEXT)")
        conn.commit()

    schema = get_schema(db_path)

    assert 'Table "customers"' in schema
    assert '"id" INTEGER' in schema
    assert '"name" TEXT' in schema


def test_prompt_excludes_reference_sql():
    record = {
        "question": "Count customers.",
        "evidence": "Count every customer.",
        "SQL": "REFERENCE_SQL_SENTINEL",
    }

    prompt = build_prompt(record, "customers(id INTEGER)")

    assert record["question"] in prompt
    assert record["evidence"] in prompt
    assert "customers(id INTEGER)" in prompt
    assert record["SQL"] not in prompt


def test_extract_plain_sql():
    assert extract_sql(" SELECT COUNT(*) FROM customers; ") == ("SELECT COUNT(*) FROM customers;")


def test_extract_fenced_sql():
    assert (
        extract_sql("```sql\nSELECT COUNT(*) FROM customers;\n```")
        == "SELECT COUNT(*) FROM customers;"
    )
