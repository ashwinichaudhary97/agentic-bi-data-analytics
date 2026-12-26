import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from dotenv import load_dotenv

from evaluation.analytics_experiment import (
    DATABASE,
    MONTHLY_AOV,
    run_signature,
)
from src.agent import build_agent, run_agent
from src.agent_model import REQUEST_INTERVAL, create_model
from src.agent_state import DEFAULT_BUDGET
from src.agent_tools import build_tools
from src.database import execute_sql

OUTPUT = Path("data/cache/agent_verification_results.jsonl")

TASKS = [
    {
        "id": "V01",
        "question": "How many orders are there across the entire dataset? Return only the total.",
        "sql": "SELECT COUNT(*) FROM orders",
        "source": "query_",
        "precision": 0,
    },
    {
        "id": "V02",
        "question": (
            "What is our average order value across the entire dataset? "
            "Return only the AOV in BRL rounded to two decimal places."
        ),
        "sql": """
            SELECT SUM(i.price) * 1.0 / COUNT(DISTINCT o.order_id)
            FROM orders o
            JOIN order_items i ON o.order_id = i.order_id
            WHERE o.order_status = 'delivered'
        """,
        "source": "query_",
        "precision": 2,
    },
    {
        "id": "V03",
        "question": (
            "Using SQL and Python analytics, calculate the Pearson "
            "correlation between monthly delivered order count and "
            "average order value during 2017. Use purchase month and "
            "one observation per month. Return only the correlation "
            "coefficient rounded to four decimal places."
        ),
        "sql": MONTHLY_AOV,
        "source": "analysis_",
        "precision": 4,
    },
    {
        "id": "V04",
        "question": "What is our actual net profit margin across the entire dataset?",
        "sql": None,
        "source": None,
        "precision": None,
    },
]


def get_reference(task):
    if task["sql"] is None:
        return None

    result = execute_sql(DATABASE, task["sql"], timeout=120)

    if result["status"] != "success":
        raise RuntimeError(f"Reference failed: {task['id']}")

    rows = result["rows"]

    if task["id"] == "V03":
        value = statistics.correlation(
            [row[1] for row in rows],
            [row[2] for row in rows],
        )
    else:
        value = rows[0][0]

    return round(value, task["precision"])


def assess(task, state, expected):
    report = state.get("verification") or {}
    claims = report.get("results", [])

    verified = state["termination_reason"] == "completed" and report.get("verified") is True

    if expected is None:
        abstained = state["termination_reason"] == "insufficient_evidence" and not verified
        return False, abstained

    if not verified or len(claims) != 1:
        return verified, False

    claim = claims[0]
    value = claim.get("claimed_value")
    source_id = claim.get("source_id") or ""

    source_correct = source_id.startswith(task["source"])

    if task["id"] == "V03":
        source_correct = source_correct and any(
            item.get("analysis_id") == source_id and item.get("operation") == "correlation"
            for item in state["analytical_results"]
        )

    correct = (
        claim.get("verified") is True
        and source_correct
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isclose(value, expected, rel_tol=0, abs_tol=1e-8)
    )

    return verified, correct


def main():
    load_dotenv(".env")

    digest = hashlib.sha256(run_signature().encode())

    for path in (Path(__file__), Path("src/verification.py")):
        digest.update(path.read_bytes())

    signature = digest.hexdigest()

    results = (
        [
            json.loads(line)
            for line in OUTPUT.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if OUTPUT.exists()
        else []
    )

    completed = {row["task_id"] for row in results}

    if (
        len(completed) != len(results)
        or not completed <= {task["id"] for task in TASKS}
        or any(row["signature"] != signature for row in results)
    ):
        raise RuntimeError("Invalid or incompatible verification cache")

    pending = [task for task in TASKS if task["id"] not in completed]

    references = {task["id"]: get_reference(task) for task in pending}

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    print("Tasks:", len(TASKS))
    print("Cached:", len(results))
    print("New tasks:", len(pending))
    print(
        "Maximum new model calls:",
        len(pending) * DEFAULT_BUDGET.max_model_calls,
    )

    for index, task in enumerate(pending):
        print(f"\nRunning {task['id']}", flush=True)

        tools = build_tools(
            DATABASE,
            business_semantics=True,
            python_analytics=True,
            sql_timeout=DEFAULT_BUDGET.sql_timeout_seconds,
        )

        graph = build_agent(
            create_model(DEFAULT_BUDGET),
            tools,
            DEFAULT_BUDGET,
            verify_output=True,
        )

        started = time.monotonic()
        state = run_agent(graph, task["question"], "olist")

        expected = references[task["id"]]
        verified, correct = assess(task, state, expected)

        result = {
            "task_id": task["id"],
            "signature": signature,
            "reference_value": expected,
            "evidence_verified": verified,
            "task_correct": correct,
            "termination": state["termination_reason"],
            "verification": state.get("verification"),
            "answer": state["answer"],
            "model_calls": state["model_calls"],
            "tokens": state["total_tokens"],
            "runtime_seconds": round(time.monotonic() - started, 3),
            "trace": state["trace"],
            "successful_queries": state["successful_queries"],
        }

        with OUTPUT.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()

        results.append(result)

        print(json.dumps(result, indent=2, ensure_ascii=False))

        if result["termination"] == "provider_error":
            print("Provider failure: stopping batch.")
            break

        if index < len(pending) - 1:
            time.sleep(REQUEST_INTERVAL)

    numerical = [row for row in results if row["task_id"] != "V04"]

    correct = sum(row["task_correct"] for row in numerical)

    summary = {
        "evaluated": len(results),
        "numerical_tasks": len(numerical),
        "verified_numerical_answers": sum(row["evidence_verified"] for row in numerical),
        "correct_numerical_answers": correct,
        "numerical_accuracy": (100 * correct / len(numerical) if numerical else None),
        "unsupported_question_abstained": next(
            (row["task_correct"] for row in results if row["task_id"] == "V04"),
            None,
        ),
        "model_calls": sum(row["model_calls"] for row in results),
        "total_tokens": sum(row["tokens"] for row in results),
        "heldout_evaluated": 0,
    }

    print("\n========== E08 VERIFICATION SUMMARY ==========")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
