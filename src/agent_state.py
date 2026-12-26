from dataclasses import dataclass
from time import monotonic
from typing import Literal

from langgraph.graph import MessagesState

TerminationReason = Literal[
    "completed",
    "model_call_limit",
    "tool_call_limit",
    "sql_attempt_limit",
    "token_limit",
    "runtime_limit",
    "insufficient_evidence",
    "provider_error",
    "security_blocked",
]


@dataclass(frozen=True)
class AgentBudget:
    max_model_calls: int = 8
    max_tool_calls: int = 12
    max_sql_attempts: int = 4
    max_total_tokens: int = 32000
    max_runtime_seconds: float = 180.0
    sql_timeout_seconds: float = 30.0
    max_completion_tokens: int = 4096

    def __post_init__(self):
        for name, value in vars(self).items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")


DEFAULT_BUDGET = AgentBudget()


class AgentState(MessagesState):
    question: str
    db_id: str
    model_calls: int
    tool_calls: int
    sql_attempts: int
    total_tokens: int
    usage_missing: int
    started_at: float
    termination_reason: TerminationReason | None


def initial_state(question: str, db_id: str) -> AgentState:
    if not question.strip():
        raise ValueError("Question must not be empty")

    if not db_id.strip():
        raise ValueError("Database ID must not be empty")

    return {
        "messages": [],
        "question": question,
        "db_id": db_id,
        "model_calls": 0,
        "tool_calls": 0,
        "sql_attempts": 0,
        "total_tokens": 0,
        "usage_missing": 0,
        "started_at": monotonic(),
        "termination_reason": None,
    }


def check_budget(
    state: AgentState,
    budget: AgentBudget = DEFAULT_BUDGET,
    *,
    next_action: Literal["model", "tool", "sql"] = "model",
) -> TerminationReason | None:
    if state["termination_reason"] is not None:
        return state["termination_reason"]

    if monotonic() - state["started_at"] >= budget.max_runtime_seconds:
        return "runtime_limit"

    if state["total_tokens"] >= budget.max_total_tokens:
        return "token_limit"

    if next_action == "model":
        if state["model_calls"] >= budget.max_model_calls:
            return "model_call_limit"

    if next_action in ("tool", "sql"):
        if state["tool_calls"] >= budget.max_tool_calls:
            return "tool_call_limit"

    if next_action == "sql":
        if state["sql_attempts"] >= budget.max_sql_attempts:
            return "sql_attempt_limit"

    return None
