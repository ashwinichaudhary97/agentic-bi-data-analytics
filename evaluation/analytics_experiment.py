import hashlib
import json
import math
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from evaluation.business_compare import business_execution_match
from src.agent import build_agent, run_agent
from src.agent_model import REQUEST_INTERVAL, create_model
from src.agent_state import DEFAULT_BUDGET
from src.agent_tools import build_tools
from src.database import execute_sql

DATABASE = Path("data/processed/olist.sqlite")
OUTPUT = Path("data/cache/agent_analytics_grounded_results.jsonl")

MONTHLY_COUNTS = """
SELECT
    substr(order_purchase_timestamp, 1, 7) AS month,
    COUNT(*) AS delivered_orders
FROM orders
WHERE order_status = 'delivered'
  AND substr(order_purchase_timestamp, 1, 4) = '2017'
GROUP BY month
ORDER BY month
"""

STATE_COUNTS = """
SELECT c.customer_state, COUNT(*)
FROM orders o
JOIN customers c ON o.customer_id = c.customer_id
WHERE o.order_status = 'delivered'
GROUP BY c.customer_state
"""

MONTHLY_AOV = """
SELECT
    substr(o.order_purchase_timestamp, 1, 7) AS month,
    COUNT(DISTINCT o.order_id) AS delivered_orders,
    SUM(i.price) / COUNT(DISTINCT o.order_id) AS average_order_value
FROM orders o
JOIN order_items i ON o.order_id = i.order_id
WHERE o.order_status = 'delivered'
  AND substr(o.order_purchase_timestamp, 1, 4) = '2017'
GROUP BY month
ORDER BY month
"""

TASKS = [
    {
        "id": "A01",
        "operation": "summary",
        "question": (
            "Using SQL and the Python analytical tool, calculate the total, "
            "mean, median, minimum, maximum and population standard deviation "
            "of monthly delivered order counts during 2017. "
            "Use the purchase month and one observation per month."
        ),
        "reference_sql": MONTHLY_COUNTS,
    },
    {
        "id": "A02",
        "operation": "growth",
        "question": (
            "Calculate the monthly growth percentage of delivered orders "
            "during 2017 using SQL and Python analytics. "
            "Use purchase months in chronological order. "
            "Leave growth undefined for January because the comparison "
            "begins in January 2017."
        ),
        "reference_sql": MONTHLY_COUNTS,
    },
    {
        "id": "A03",
        "operation": "contribution",
        "question": (
            "Using SQL and Python analytics, calculate each customer state's "
            "percentage contribution to all delivered orders "
            "over the entire dataset."
        ),
        "reference_sql": STATE_COUNTS,
    },
    {
        "id": "A04",
        "operation": "correlation",
        "question": (
            "Use SQL and Python analytics to calculate the Pearson correlation "
            "between monthly delivered order count and average order value "
            "during 2017. Use purchase month, delivered merchandise value "
            "excluding freight, and distinct delivered order count. "
            "Use one observation per month."
        ),
        "reference_sql": MONTHLY_AOV,
    },
    {
        "id": "A05",
        "operation": "sql_only",
        "question": "How many orders are there across the entire dataset?",
        "reference_sql": "SELECT COUNT(*) FROM orders",
    },
]


def close(actual, expected):
    return (
        isinstance(actual, (int, float))
        and not isinstance(actual, bool)
        and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-6)
    )


def reference_result(task):
    result = execute_sql(
        DATABASE,
        task["reference_sql"],
        timeout=120,
    )

    if result["status"] != "success":
        raise RuntimeError(f"Reference execution failed: {task['id']}")

    return result["rows"]


def verify_analysis(operation, analysis, reference):
    if analysis["operation"] != operation:
        return False

    result = analysis["result"]

    if operation == "summary":
        values = sorted(row[1] for row in reference)
        count = len(values)
        average = sum(values) / count
        median = (values[(count - 1) // 2] + values[count // 2]) / 2

        expected = {
            "count": count,
            "total": sum(values),
            "mean": average,
            "median": median,
            "minimum": min(values),
            "maximum": max(values),
            "population_stddev": math.sqrt(sum((value - average) ** 2 for value in values) / count),
        }

        return all(close(result.get(key), value) for key, value in expected.items())

    if operation == "growth":
        expected = []

        for index, (month, value) in enumerate(reference):
            previous = reference[index - 1][1] if index else None

            expected.append(
                (
                    month,
                    value,
                    100 * (value - previous) / previous if previous else None,
                )
            )

        actual = [(row["period"], row["value"], row["growth_percent"]) for row in result["periods"]]

        # Growth ordering must also match the chronological reference.
        return [row[0] for row in actual] == [
            row[0] for row in expected
        ] and business_execution_match(actual, expected)

    if operation == "contribution":
        total = sum(row[1] for row in reference)

        expected = [(label, value, 100 * value / total) for label, value in reference]

        actual = [
            (
                row["group"],
                row["value"],
                row["contribution_percent"],
            )
            for row in result["groups"]
        ]

        return close(result["total"], total) and business_execution_match(actual, expected)

    if operation == "correlation":
        x = [row[1] for row in reference]
        y = [row[2] for row in reference]

        mean_x = sum(x) / len(x)
        mean_y = sum(y) / len(y)

        numerator = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y, strict=True))

        denominator = math.sqrt(
            sum((a - mean_x) ** 2 for a in x) * sum((b - mean_y) ** 2 for b in y)
        )

        return (
            close(result["coefficient"], numerator / denominator)
            and result["paired_observations"] == len(reference)
            and result["missing_pairs"] == 0
        )

    return False


def run_task(task):
    reference = reference_result(task)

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
    )

    started = time.monotonic()

    state = run_agent(graph, task["question"], "olist")

    analyses = state["analytical_results"]
    completed = state["termination_reason"] == "completed"

    analytics_calls = sum(row["tool"] == "analyze_query_result" for row in state["trace"])

    if task["operation"] == "sql_only":
        queries = list(state["query_results"].values())

        correct = (
            completed
            and analytics_calls == 0
            and bool(queries)
            and business_execution_match(queries[-1]["rows"], reference)
        )

    else:
        # Select the last analytical result, never the best
        # matching result chosen using the reference answer.
        correct = (
            completed
            and bool(analyses)
            and verify_analysis(
                task["operation"],
                analyses[-1],
                reference,
            )
        )

    return {
        "task_id": task["id"],
        "expected_operation": task["operation"],
        "evidence_correct": bool(correct),
        "termination": state["termination_reason"],
        "model_calls": state["model_calls"],
        "tool_calls": state["tool_calls"],
        "sql_attempts": state["sql_attempts"],
        "analytics_calls": analytics_calls,
        "tokens": state["total_tokens"],
        "runtime_seconds": round(time.monotonic() - started, 3),
        "answer": state["answer"],
        "trace": state["trace"],
        "successful_queries": state["successful_queries"],
        "analytical_evidence": analyses,
    }


def run_signature():
    digest = hashlib.sha256()

    digest.update(json.dumps(TASKS, sort_keys=True).encode())
    digest.update(os.environ["QUBRID_MODEL"].encode())
    digest.update(os.environ["QUBRID_BASE_URL"].encode())
    digest.update(repr(DEFAULT_BUDGET).encode())

    sources = [
        "src/agent.py",
        "src/agent_state.py",
        "src/agent_tools.py",
        "src/agent_model.py",
        "src/analytics.py",
        "src/database.py",
        "src/schema_context.py",
        "src/schema_linking.py",
        "src/semantics.py",
        "src/semantic_refinement.py",
        "config/business_metrics.yaml",
        "evaluation/business_compare.py",
        "uv.lock",
        __file__,
    ]

    for path in sources:
        digest.update(Path(path).read_bytes())

    with DATABASE.open("rb") as file:
        digest.update(hashlib.file_digest(file, "sha256").digest())

    return digest.hexdigest()


def main():
    load_dotenv(".env")

    signature = run_signature()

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
        raise RuntimeError("Invalid or incompatible analytical cache")

    pending = [task for task in TASKS if task["id"] not in completed]

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    print("Analytical tasks:", len(TASKS))
    print("Cached:", len(results))
    print("New tasks:", len(pending))
    print("Maximum model calls:", len(pending) * DEFAULT_BUDGET.max_model_calls)

    for index, task in enumerate(pending):
        print(f"\nRunning {task['id']} | {task['operation']}", flush=True)

        result = run_task(task)
        result["signature"] = signature

        with OUTPUT.open("a", encoding="utf-8") as file:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")
            file.flush()

        results.append(result)

        print(
            json.dumps(
                {
                    "task": result["task_id"],
                    "evidence_correct": result["evidence_correct"],
                    "termination": result["termination"],
                    "model_calls": result["model_calls"],
                    "analytics_calls": result["analytics_calls"],
                    "tokens": result["tokens"],
                },
                indent=2,
            )
        )

        print("Answer:", result["answer"])

        for trace in result["trace"]:
            print("Tool:", trace["tool"], "|", trace["status"])

        if result["termination"] == "provider_error":
            print("Provider failure: stopping batch.")
            break

        if index < len(pending) - 1:
            time.sleep(REQUEST_INTERVAL)

    correct = sum(row["evidence_correct"] for row in results)

    print("\n========== ANALYTICAL EVALUATION SUMMARY ==========")
    print(
        json.dumps(
            {
                "evaluated": len(results),
                "correct_evidence": correct,
                "evidence_accuracy": (100 * correct / len(results) if results else None),
                "model_calls": sum(row["model_calls"] for row in results),
                "analytics_calls": sum(row["analytics_calls"] for row in results),
                "tokens": sum(row["tokens"] for row in results),
                "heldout_evaluated": 0,
                "final_claim_verification": "not evaluated",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
