import sqlite3
from contextlib import closing

from evaluation.schema_linking import rank_schema, retrieve_values


def test_schema_linking_prioritizes_relevant_tables():
    schema = (
        'Table "products":\n'
        '  "id" INTEGER\n'
        '  "weight" REAL -- Description: Product weight\n\n'
        'Table "customers":\n'
        '  "id" INTEGER\n'
        '  "city" TEXT -- Description: Customer city'
    )

    linked = rank_schema(schema, "Find customers by city")

    assert linked.startswith('Table "customers":')
    assert "Description: Customer city" in linked
    assert "Description: Product weight" not in linked
    assert '"weight" REAL' in linked


def test_schema_linking_preserves_join_relationships():
    schema = (
        'Table "orders":\n'
        '  "customer_id" INTEGER\n'
        '  "amount" REAL\n'
        '  FOREIGN KEY ("customer_id") REFERENCES "customers" ("id")\n\n'
        'Table "customers":\n'
        '  "id" INTEGER [PRIMARY KEY POSITION 1]'
    )

    linked = rank_schema(schema, "Calculate total order amount")

    assert 'Table "customers":' in linked
    assert '"customer_id" INTEGER' in linked
    assert 'FOREIGN KEY ("customer_id") REFERENCES "customers" ("id")' in linked


def test_value_grounding_retrieves_matching_database_values(tmp_path):
    db_path = tmp_path / "test.sqlite"

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE customers (city TEXT)")
        conn.executemany(
            "INSERT INTO customers VALUES (?)",
            [("Delhi",), ("Mumbai",), ("Delhi",)],
        )
        conn.commit()

    matches = retrieve_values(db_path, "Find customers in Delhi city")

    assert matches == ['"customers"."city": [\'Delhi\']']
