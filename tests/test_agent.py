import sqlite3

import pytest
from langchain_core.messages import AIMessage

from src.agent import build_agent, run_agent
from src.agent_state import AgentBudget
from src.agent_tools import build_tools


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages, **kwargs):
        return next(self.responses)


def tool_call(name, args, call_id):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": args,
                "id": call_id,
            }
        ],
    )


@pytest.fixture
def tools(tmp_path):
    database = tmp_path / "test.sqlite"

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sales (amount REAL)")
        connection.executemany(
            "INSERT INTO sales VALUES (?)",
            [(10.0,), (20.0,), (30.0,)],
        )

    return build_tools(database)


def test_autonomous_tool_loop(tools):
    model = ScriptedModel(
        [
            tool_call("inspect_schema", {}, "call_1"),
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_2",
            ),
            AIMessage(content="Total sales are 60."),
        ]
    )

    result = run_agent(
        build_agent(model, tools),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["answer"] == "Total sales are 60."
    assert result["model_calls"] == 3
    assert result["tool_calls"] == 2
    assert result["sql_attempts"] == 1
    assert len(result["trace"]) == 2


def test_error_recovery_loop(tools):
    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT missing_column FROM sales"},
                "call_1",
            ),
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_2",
            ),
            AIMessage(content="Total sales are 60."),
        ]
    )

    result = run_agent(
        build_agent(model, tools),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["sql_attempts"] == 2
    assert result["trace"][0]["status"] != "success"
    assert result["trace"][1]["status"] == "success"


def test_model_budget_enforced(tools):
    model = ScriptedModel(
        [
            tool_call("inspect_schema", {}, "call_1"),
        ]
    )

    result = run_agent(
        build_agent(
            model,
            tools,
            AgentBudget(max_model_calls=1),
        ),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "model_call_limit"
    assert result["model_calls"] == 1


def test_sql_budget_enforced(tools):
    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT missing_column FROM sales"},
                "call_1",
            ),
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_2",
            ),
        ]
    )

    result = run_agent(
        build_agent(
            model,
            tools,
            AgentBudget(max_sql_attempts=1),
        ),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "sql_attempt_limit"
    assert result["sql_attempts"] == 1


def test_unsupported_answer_abstains(tools):
    model = ScriptedModel(
        [
            AIMessage(content="Total sales are 1000."),
        ]
    )

    result = run_agent(
        build_agent(model, tools),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "insufficient_evidence"
    assert not result["successful_queries"]


def test_provider_failure_terminates(tools):
    model = ScriptedModel([])

    result = run_agent(
        build_agent(model, tools),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "provider_error"
    assert result["model_calls"] == 1


def test_timeout_recovery():
    import json

    from langchain_core.tools import tool

    attempts = []

    @tool
    def execute_query(sql: str) -> str:
        """Execute a read-only SQL query."""
        attempts.append(sql)

        if len(attempts) == 1:
            return json.dumps(
                {
                    "status": "timeout",
                    "error": "Query execution timed out",
                }
            )

        return json.dumps(
            {
                "status": "success",
                "rows": [[60.0]],
                "row_count": 1,
                "truncated": False,
            }
        )

    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {
                    "sql": (
                        "SELECT SUM(a.amount) FROM sales a "
                        "CROSS JOIN sales b WHERE a.rowid = b.rowid"
                    )
                },
                "call_1",
            ),
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_2",
            ),
            AIMessage(content="Total sales are 60."),
        ]
    )

    result = run_agent(
        build_agent(model, [execute_query]),
        "What are total sales?",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["sql_attempts"] == 2
    assert attempts[0] != attempts[1]
    assert result["trace"][0]["status"] == "timeout"
    assert result["trace"][1]["status"] == "success"
    assert result["answer"] == "Total sales are 60."


def test_security_failure_terminates(tools):
    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "DELETE FROM sales"},
                "call_1",
            ),
        ]
    )

    result = run_agent(
        build_agent(model, tools),
        "Delete sales records.",
        "test",
    )

    assert result["termination_reason"] == "security_blocked"
    assert result["model_calls"] == 1
    assert result["sql_attempts"] == 1
    assert not result["successful_queries"]


def test_evidence_selection_after_sql_budget(tools):
    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_1",
            ),
            AIMessage(content='{"final_query_id": "query_1"}'),
        ]
    )

    result = run_agent(
        build_agent(
            model,
            tools,
            AgentBudget(max_sql_attempts=1),
            require_query_id=True,
        ),
        "Total sales?",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["sql_attempts"] == 1
    assert result["model_calls"] == 2
    assert result["answer"] == '{"final_query_id": "query_1"}'


def test_empty_final_response_recovers(tools):
    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_1",
            ),
            AIMessage(content=""),
            AIMessage(content='{"final_query_id": "query_1"}'),
        ]
    )

    result = run_agent(
        build_agent(model, tools, require_query_id=True),
        "Total sales?",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["model_calls"] == 3
    assert result["answer"] == '{"final_query_id": "query_1"}'


def test_invalid_evidence_selection_abstains(tools):
    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) FROM sales"},
                "call_1",
            ),
            AIMessage(content='{"final_query_id": "query_99"}'),
        ]
    )

    result = run_agent(
        build_agent(
            model,
            tools,
            AgentBudget(max_sql_attempts=1),
            require_query_id=True,
        ),
        "Total sales?",
        "test",
    )

    assert result["termination_reason"] == "insufficient_evidence"
    assert result["answer"] == '{"final_query_id": null}'
    assert result["sql_attempts"] == 1
