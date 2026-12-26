from time import monotonic

import pytest

from src.agent_state import (
    DEFAULT_BUDGET,
    AgentBudget,
    check_budget,
    initial_state,
)


def test_initial_state():
    state = initial_state("What is total revenue?", "olist")

    assert state["db_id"] == "olist"
    assert state["messages"] == []
    assert state["model_calls"] == 0
    assert state["tool_calls"] == 0
    assert state["sql_attempts"] == 0
    assert state["total_tokens"] == 0
    assert state["termination_reason"] is None
    assert check_budget(state) is None


@pytest.mark.parametrize(
    ("field", "limit", "action", "reason"),
    [
        (
            "model_calls",
            DEFAULT_BUDGET.max_model_calls,
            "model",
            "model_call_limit",
        ),
        (
            "tool_calls",
            DEFAULT_BUDGET.max_tool_calls,
            "tool",
            "tool_call_limit",
        ),
        (
            "sql_attempts",
            DEFAULT_BUDGET.max_sql_attempts,
            "sql",
            "sql_attempt_limit",
        ),
        (
            "total_tokens",
            DEFAULT_BUDGET.max_total_tokens,
            "model",
            "token_limit",
        ),
    ],
)
def test_resource_limits(field, limit, action, reason):
    state = initial_state("Test question", "olist")

    state[field] = limit - 1
    assert check_budget(state, next_action=action) is None

    state[field] = limit
    assert check_budget(state, next_action=action) == reason


def test_runtime_limit():
    state = initial_state("Test question", "olist")

    state["started_at"] = monotonic() - DEFAULT_BUDGET.max_runtime_seconds - 1

    assert check_budget(state) == "runtime_limit"


def test_existing_termination_preserved():
    state = initial_state("Test question", "olist")
    state["termination_reason"] = "security_blocked"

    assert check_budget(state) == "security_blocked"


def test_action_specific_limits():
    state = initial_state("Test question", "olist")

    state["sql_attempts"] = DEFAULT_BUDGET.max_sql_attempts

    assert check_budget(state, next_action="sql") == "sql_attempt_limit"
    assert check_budget(state, next_action="model") is None
    assert check_budget(state, next_action="tool") is None


def test_invalid_budget():
    with pytest.raises(ValueError):
        AgentBudget(max_model_calls=0)


def test_empty_question_rejected():
    with pytest.raises(ValueError):
        initial_state(" ", "olist")
