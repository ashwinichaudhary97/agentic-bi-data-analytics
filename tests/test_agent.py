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


def test_sql_python_orchestration_uses_complete_results(tmp_path):
    database = tmp_path / "analytics.sqlite"

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sales (amount INTEGER)")
        connection.executemany(
            "INSERT INTO sales VALUES (?)",
            [(i,) for i in range(1, 61)],
        )

    tools = build_tools(database, python_analytics=True)

    analytics_tool = next(tool for tool in tools if tool.name == "analyze_query_result")

    assert (
        "query_results" not in (analytics_tool.tool_call_schema.model_json_schema()["properties"])
    )

    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT amount FROM sales"},
                "call_1",
            ),
            tool_call(
                "analyze_query_result",
                {
                    "query_id": "query_1",
                    "operation": "summary",
                    "value_column": "amount",
                },
                "call_2",
            ),
            AIMessage(content="The total amount is 1830."),
        ]
    )

    result = run_agent(
        build_agent(model, tools),
        "Summarize sales amounts.",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["sql_attempts"] == 1
    assert result["tool_calls"] == 2

    analysis = result["analytical_results"][0]

    assert analysis["analysis_id"] == "analysis_1"
    assert analysis["source_query_id"] == "query_1"
    assert analysis["input_rows"] == 60
    assert analysis["result"]["total"] == 1830

    for message in result["messages"]:
        if getattr(message, "name", None) == "execute_query":
            assert "_analysis_rows" not in str(message.content)


def test_analytical_state_isolated_between_agent_runs(tmp_path):
    database = tmp_path / "isolated.sqlite"

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sales (amount INTEGER)")
        connection.execute("INSERT INTO sales VALUES (100)")

    tools = build_tools(database, python_analytics=True)

    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT amount FROM sales"},
                "call_1",
            ),
            AIMessage(content="Sales amount is 100."),
            tool_call(
                "analyze_query_result",
                {
                    "query_id": "query_1",
                    "operation": "summary",
                    "value_column": "amount",
                },
                "call_2",
            ),
            AIMessage(content="Insufficient evidence."),
        ]
    )

    graph = build_agent(model, tools)

    first = run_agent(graph, "What are sales?", "test")
    second = run_agent(graph, "Summarize previous sales.", "test")

    assert "query_1" in first["query_results"]
    assert not second["query_results"]
    assert not second["analytical_results"]
    assert second["trace"][0]["status"] == "error"
    assert second["termination_reason"] == "insufficient_evidence"


def test_agent_verified_business_answer(tmp_path):
    database = tmp_path / "verification.sqlite"

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sales (amount INTEGER)")
        connection.executemany(
            "INSERT INTO sales VALUES (?)",
            [(10,), (20,), (30,)],
        )

    tools = build_tools(database, python_analytics=True)

    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) AS total FROM sales"},
                "call_1",
            ),
            AIMessage(
                content=(
                    '{"claims":[{"source_id":"query_1","row_index":0,"column":"total","value":60}]}'
                )
            ),
        ]
    )

    result = run_agent(
        build_agent(model, tools, verify_output=True),
        "What is total sales amount?",
        "test",
    )

    assert result["termination_reason"] == "completed"
    assert result["verification"]["verified"] is True
    assert "| total | 60 | query_1 |" in result["answer"]


def test_agent_rejects_unverified_business_answer(tmp_path):
    database = tmp_path / "verification.sqlite"

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sales (amount INTEGER)")
        connection.execute("INSERT INTO sales VALUES (100)")

    tools = build_tools(database, python_analytics=True)

    model = ScriptedModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) AS total FROM sales"},
                "call_1",
            ),
            AIMessage(
                content=(
                    '{"claims":[{"source_id":"query_1",'
                    '"row_index":0,"column":"total","value":999}]}'
                )
            ),
        ]
    )

    result = run_agent(
        build_agent(model, tools, verify_output=True),
        "What is total sales amount?",
        "test",
    )

    assert result["termination_reason"] == "insufficient_evidence"
    assert result["verification"]["verified"] is False
    assert "999" not in result["answer"]


def test_persistent_agent_followup_uses_fresh_evidence(tmp_path):
    from src.sessions import SessionStore, run_session_turn

    database = tmp_path / "sales.sqlite"

    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE sales (amount INTEGER)")
        connection.executemany(
            "INSERT INTO sales VALUES (?)",
            [(10,), (20,), (30,)],
        )

    class RecordingModel(ScriptedModel):
        def __init__(self, responses):
            super().__init__(responses)
            self.requests = []

        def invoke(self, messages, **kwargs):
            self.requests.append(messages)
            return super().invoke(messages, **kwargs)

    model = RecordingModel(
        [
            tool_call(
                "execute_query",
                {"sql": "SELECT SUM(amount) AS total FROM sales"},
                "call_1",
            ),
            AIMessage(
                content=(
                    '{"claims":[{"source_id":"query_1","row_index":0,"column":"total","value":60}]}'
                )
            ),
            tool_call(
                "execute_query",
                {"sql": "SELECT AVG(amount) AS average FROM sales"},
                "call_2",
            ),
            AIMessage(
                content=(
                    '{"claims":[{"source_id":"query_1",'
                    '"row_index":0,"column":"average","value":20}]}'
                )
            ),
            AIMessage(
                content=(
                    '{"claims":[{"source_id":"query_1",'
                    '"row_index":0,"column":"average","value":20}]}'
                )
            ),
        ]
    )

    graph = build_agent(
        model,
        build_tools(database, python_analytics=True),
        verify_output=True,
    )

    path = tmp_path / "sessions.sqlite3"
    store = SessionStore(path)
    session_id = store.create_session("test")

    first = run_session_turn(
        graph,
        store,
        session_id,
        "What are total sales?",
        "test",
    )

    second = run_session_turn(
        graph,
        SessionStore(path),
        session_id,
        "And the average?",
        "test",
    )

    assert first["verification"]["verified"]
    assert second["verification"]["verified"]
    assert "What are total sales?" in model.requests[2][1].content
    assert "And the average?" in model.requests[2][1].content
    assert second["query_results"]["query_1"]["rows"] == [[20.0]]
    assert second["sql_attempts"] == 1

    third = run_session_turn(
        graph,
        store,
        session_id,
        "Repeat the previous answer without executing SQL.",
        "test",
    )

    assert third["termination_reason"] == "insufficient_evidence"
    assert third["query_results"] == {}
    assert len(store.history(session_id, "test")) == 3
