import json
import sqlite3

import pytest

from src.agent_tools import build_tools


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "test.sqlite"

    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, amount REAL)")
        connection.executemany(
            "INSERT INTO sales VALUES (?, ?)",
            [(i, float(i)) for i in range(1, 61)],
        )

    return path


def tool_map(database, business_semantics=False):
    return {
        tool.name: tool
        for tool in build_tools(
            database,
            business_semantics=business_semantics,
        )
    }


def test_tool_registration(database):
    tools = tool_map(database)

    assert set(tools) == {
        "inspect_schema",
        "find_relevant_schema",
        "execute_query",
    }

    assert "resolve_business_metrics" in tool_map(
        database,
        business_semantics=True,
    )


def test_execute_query(database):
    tools = tool_map(database)

    result = json.loads(tools["execute_query"].invoke({"sql": "SELECT SUM(amount) FROM sales"}))

    assert result["status"] == "success"
    assert result["columns"] == ["SUM(amount)"]
    assert result["rows"] == [[1830.0]]
    assert result["row_count"] == 1
    assert result["truncated"] is False


def test_bounded_observation(database):
    tools = tool_map(database)

    result = json.loads(tools["execute_query"].invoke({"sql": "SELECT * FROM sales ORDER BY id"}))

    assert result["status"] == "success"
    assert result["columns"] == ["id", "amount"]
    assert result["row_count"] == 60
    assert len(result["rows"]) == 50
    assert result["truncated"] is True


def test_write_query_blocked(database):
    tools = tool_map(database)

    result = json.loads(tools["execute_query"].invoke({"sql": "DELETE FROM sales"}))

    assert result["status"] != "success"

    with sqlite3.connect(database) as connection:
        count = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]

    assert count == 60


def test_invalid_query_returns_observation(database):
    tools = tool_map(database)

    result = json.loads(tools["execute_query"].invoke({"sql": "SELECT * FROM nonexistent_table"}))

    assert result["status"] != "success"
    assert result["error"]


def test_business_metric_tool(database):
    tools = tool_map(
        database,
        business_semantics=True,
    )

    context = tools["resolve_business_metrics"].invoke(
        {"question": "What is our average order value?"}
    )

    assert "gross_merchandise_value" in context
    assert "delivered_orders" in context


def test_missing_database_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_tools(tmp_path / "missing.sqlite")
