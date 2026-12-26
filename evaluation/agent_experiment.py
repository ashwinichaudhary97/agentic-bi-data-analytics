import argparse
import hashlib
import json
import os
from pathlib import Path
from time import monotonic, sleep

from dotenv import load_dotenv

from evaluation.evaluate import execute_sql, execution_match
from src.agent import build_agent, run_agent
from src.agent_model import REQUEST_INTERVAL, create_model
from src.agent_state import DEFAULT_BUDGET
from src.agent_tools import build_tools

DATASET = Path("data/raw/bird/mini_dev_sqlite.jsonl")
DATABASES = Path("data/raw/bird/minidev/MINIDEV/dev_databases")
SELECTION = Path("data/cache/agent_diagnostic_selection.json")
OUTPUT = Path("data/cache/agent_diagnostic_v2_results.jsonl")

OUTPUT_CONTRACT = """
Benchmark output requirements:
- Use the supplied evidence when relevant.
- Return exactly the columns and rows requested.
- Intermediate exploratory queries are allowed.
- Execute the final SQL before submitting it.
- Successful SQL observations contain a query_id.
- Select the query_id that supports your complete final answer.
- Your final response must be a JSON object containing final_query_id.
- Never regenerate the SQL or invent a query identifier.
- If unable to answer, return {"final_query_id": null}.
- Do not include Markdown or explanatory text outside the JSON object.
""".strip()


def build_question(record):
    return (
        f"Question: {record['question']}\n\n"
        f"Evidence: {record.get('evidence') or 'None'}\n\n"
        f"{OUTPUT_CONTRACT}"
    )


def select_final_sql(answer, successful_queries):
    text = answer.strip()

    if text.startswith("```") and text.endswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1])

    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return None

    if not isinstance(payload, dict):
        return None

    query_id = payload.get("final_query_id")

    if not isinstance(query_id, str):
        return None

    registry = {f"query_{index}": sql for index, sql in enumerate(successful_queries, start=1)}

    return registry.get(query_id)


def read_jsonl(path):
    if not path.exists():
        return []

    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def load_tasks():
    selection = json.loads(SELECTION.read_text(encoding="utf-8-sig"))

    records = {str(record["question_id"]): record for record in read_jsonl(DATASET)}

    tasks = [(records[str(item["question_id"])], item) for item in selection]

    assert len(tasks) == 20
    assert len({str(record["question_id"]) for record, _ in tasks}) == 20

    return tasks


def run_signature():
    digest = hashlib.sha256()

    paths = [
        DATASET,
        SELECTION,
        Path("src/agent.py"),
        Path("src/agent_state.py"),
        Path("src/agent_tools.py"),
        Path("src/agent_model.py"),
        Path("evaluation/evaluate.py"),
        Path("evaluation/schema_context.py"),
        Path("evaluation/schema_linking.py"),
        Path("uv.lock"),
        Path(__file__),
    ]

    for path in paths:
        digest.update(path.read_bytes())

    digest.update(os.environ["QUBRID_MODEL"].encode())
    digest.update(os.environ["QUBRID_BASE_URL"].encode())
    digest.update(repr(DEFAULT_BUDGET).encode())

    return digest.hexdigest()


def evaluate_task(record, selection, signature):
    db_id = record["db_id"]
    database = DATABASES / db_id / f"{db_id}.sqlite"

    reference = execute_sql(
        database,
        record["SQL"],
        timeout=120,
    )

    if reference["status"] != "success":
        raise RuntimeError(f"Reference execution failed: {record['question_id']}")

    budget = DEFAULT_BUDGET

    tools = build_tools(
        database,
        sql_timeout=budget.sql_timeout_seconds,
    )

    graph = build_agent(
        create_model(budget),
        tools,
        budget,
    )

    started = monotonic()

    state = run_agent(
        graph,
        build_question(record),
        db_id,
    )

    runtime = monotonic() - started

    final_sql = select_final_sql(
        state["answer"],
        state["successful_queries"],
    )

    correct = False
    status = "no_valid_final_sql"
    error = None

    if final_sql and state["termination_reason"] == "completed":
        predicted = execute_sql(
            database,
            final_sql,
            timeout=30,
        )

        status = predicted["status"]
        error = predicted.get("error")

        if status == "success":
            correct = bool(
                execution_match(
                    predicted["rows"],
                    reference["rows"],
                )
            )

    return {
        "question_id": record["question_id"],
        "db_id": db_id,
        "difficulty": record.get("difficulty"),
        "category": selection["category"],
        "baseline_correct": selection["baseline_correct"],
        "baseline_status": selection["baseline_status"],
        "correct": correct,
        "status": status,
        "error": error,
        "final_sql": final_sql,
        "answer": state["answer"],
        "termination_reason": state["termination_reason"],
        "model_calls": state["model_calls"],
        "tool_calls": state["tool_calls"],
        "sql_attempts": state["sql_attempts"],
        "total_tokens": state["total_tokens"],
        "usage_missing": state["usage_missing"],
        "runtime_seconds": round(runtime, 3),
        "trace": state["trace"],
        "successful_queries": state["successful_queries"],
        "messages": [message.model_dump(mode="json") for message in state["messages"]],
        "run_signature": signature,
    }


def summarize(results):
    count = len(results)

    if not count:
        return {"evaluated": 0}

    correct = sum(r["correct"] for r in results)
    baseline = sum(r["baseline_correct"] for r in results)

    return {
        "evaluated": count,
        "baseline_correct": baseline,
        "agent_correct": correct,
        "baseline_accuracy": baseline / count,
        "agent_accuracy": correct / count,
        "execution_success": sum(r["status"] == "success" for r in results) / count,
        "improvements": sum(r["correct"] and not r["baseline_correct"] for r in results),
        "regressions": sum(not r["correct"] and r["baseline_correct"] for r in results),
        "model_calls": sum(r["model_calls"] for r in results),
        "total_tokens": sum(r["total_tokens"] for r in results),
        "usage_missing": sum(r["usage_missing"] for r in results),
        "mean_runtime_seconds": sum(r["runtime_seconds"] for r in results) / count,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-new",
        type=int,
        default=0,
        choices=range(21),
    )

    parser.add_argument("--pilot", action="store_true")

    args = parser.parse_args()

    load_dotenv(".env")

    tasks = load_tasks()
    signature = run_signature()
    results = read_jsonl(OUTPUT)

    valid_ids = {str(record["question_id"]) for record, _ in tasks}

    completed = {str(record["question_id"]) for record in results}

    assert len(completed) == len(results), "Duplicate cache IDs"
    assert completed <= valid_ids, "Unexpected cached question"

    assert all(record["run_signature"] == signature for record in results), (
        "Cached results use a different configuration"
    )

    if args.pilot:
        categories = set()
        pilot = []

        for record, selection in tasks:
            category = selection["category"]

            if category not in categories:
                categories.add(category)
                pilot.append((record, selection))

        tasks = pilot

    pending = [
        (record, selection)
        for record, selection in tasks
        if str(record["question_id"]) not in completed
    ][: args.max_new]

    print("Cached results:", len(results))
    print("New questions scheduled:", len(pending))
    print(
        "Maximum new model calls:",
        len(pending) * DEFAULT_BUDGET.max_model_calls,
    )

    for record, selection in pending:
        print(
            f"Running Q{record['question_id']} ({selection['category']})",
            flush=True,
        )

        result = evaluate_task(
            record,
            selection,
            signature,
        )

        OUTPUT.parent.mkdir(parents=True, exist_ok=True)

        with OUTPUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()

        results.append(result)

        print(
            "Correct:",
            result["correct"],
            "| Status:",
            result["status"],
            "| Calls:",
            result["model_calls"],
            "| Tokens:",
            result["total_tokens"],
            flush=True,
        )

        if result["termination_reason"] == "provider_error":
            print("Provider failure: stopping batch.")
            break

        sleep(REQUEST_INTERVAL)

    print(json.dumps(summarize(results), indent=2))


if __name__ == "__main__":
    main()
