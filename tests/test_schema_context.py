import sqlite3
from contextlib import closing

from evaluation.schema_context import describe_column, get_enriched_schema


def test_enriched_schema_includes_metadata_and_relationships(tmp_path):
    db_path = tmp_path / "test.sqlite"

    with closing(sqlite3.connect(db_path)) as conn:
        conn.executescript(
            """
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY
            );

            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER REFERENCES customers(id),
                amount REAL
            );
            """
        )
        conn.commit()

    descriptions = tmp_path / "database_description"
    descriptions.mkdir()

    (descriptions / "orders.csv").write_text(
        "original_column_name,column_name,column_description,"
        "data_format,value_description\n"
        "amount,Order amount,Total order value,real,USD\n",
        encoding="utf-8",
    )

    schema = get_enriched_schema(db_path)

    assert 'Table "orders"' in schema
    assert '"id" INTEGER [PRIMARY KEY POSITION 1]' in schema
    assert '"amount" REAL' in schema
    assert "Name: Order amount" in schema
    assert "Description: Total order value" in schema
    assert "Values: USD" in schema
    assert 'FOREIGN KEY ("customer_id") REFERENCES "customers" ("id")' in schema


def test_enriched_schema_without_description_files(tmp_path):
    db_path = tmp_path / "test.sqlite"

    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE products (id INTEGER PRIMARY KEY, name TEXT)")
        conn.commit()

    schema = get_enriched_schema(db_path)

    assert 'Table "products"' in schema
    assert '"name" TEXT' in schema
    assert "PRIMARY KEY" in schema


def test_description_removes_redundant_metadata():
    metadata = {
        "column_name": "amount",
        "column_description": "Total order value",
        "value_description": "Total order value",
    }

    assert describe_column("amount", metadata) == ("Description: Total order value")

    assert (
        describe_column(
            "amount",
            {
                "column_name": "",
                "column_description": "amount",
                "value_description": "unuseful",
            },
        )
        == ""
    )
