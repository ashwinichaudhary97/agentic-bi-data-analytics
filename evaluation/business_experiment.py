import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from evaluation.business_compare import business_execution_match
from evaluation.evaluate import execute_sql, load_jsonl
from evaluation.sql_baseline import (
    MAX_COMPLETION_TOKENS,
    REASONING_EFFORT,
    REQUEST_INTERVAL,
    SYSTEM_PROMPT,
    generate_sql,
    get_schema,
)
from src.semantic_refinement import build_refined_context
from src.semantics import CATALOGUE_PATH, build_semantic_context

TASKS = Path("evaluation/business_tasks.jsonl")
DATABASE = Path("data/processed/olist.sqlite")
CACHE = Path("data/cache")
TASK_HASH = "ab5425c7011cbb6bde80fa1964a4a4c93a306d211e2198f105e97a10d8f2fccf"

RELATIONSHIPS = """
Database relationships:
- orders.customer_id = customers.customer_id
- order_items.order_id = orders.order_id
- order_payments.order_id = orders.order_id
- order_reviews.order_id = orders.order_id
- order_items.product_id = products.product_id
- order_items.seller_id = sellers.seller_id
- products.product_category_name =
  category_translation.product_category_name
"""


def development_tasks():
    if hashlib.sha256(TASKS.read_bytes()).hexdigest() != TASK_HASH:
        raise ValueError("Business task dataset hash mismatch")

    tasks = [task for task in load_jsonl(TASKS) if task["split"] == "development"]

    if len(tasks) != 25:
        raise ValueError("Unexpected development task count")

    return tasks


def generation_record(task, mode):
    if mode not in ("control", "semantic", "refined"):
        raise ValueError("Unknown experiment mode")

    evidence = ""

    if mode == "semantic":
        evidence = build_semantic_context(task["question"])
    elif mode == "refined":
        evidence = build_refined_context(task["question"])

    return {
        "question_id": task["question_id"],
        "db_id": "olist",
        "question": task["question"],
        "evidence": evidence,
    }


def experiment_signature(mode, model, schema):
    config = {
        "mode": mode,
        "model": model,
        "schema": schema,
        "system_prompt": SYSTEM_PROMPT,
        "reasoning_effort": REASONING_EFFORT,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "task_hash": TASK_HASH,
        "catalogue_hash": (
            hashlib.sha256(CATALOGUE_PATH.read_bytes()).hexdigest()
            if mode in ("semantic", "refined")
            else None
        ),
    }

    if mode == "refined":
        config["refinement_hash"] = hashlib.sha256(
            Path("src/semantic_refinement.py").read_bytes()
        ).hexdigest()

    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def generate(mode, max_new):
    tasks = development_tasks()
    schema = get_schema(DATABASE) + "\n" + RELATIONSHIPS

    load_dotenv(".env")
    model = os.environ["QUBRID_MODEL"]

    signature = experiment_signature(mode, model, schema)

    CACHE.mkdir(parents=True, exist_ok=True)
    output = CACHE / f"business_{mode}_predictions.jsonl"

    completed = set()
    allowed = {task["question_id"] for task in tasks}

    if output.exists():
        for row in load_jsonl(output):
            qid = row["question_id"]

            if qid not in allowed or qid in completed:
                raise ValueError("Invalid cached question ID")

            if row["signature"] != signature:
                raise ValueError("Cached experiment configuration mismatch")

            completed.add(qid)

    pending = [task for task in tasks if task["question_id"] not in completed][:max_new]

    print(f"Mode: {mode}")
    print(f"Previously completed: {len(completed)}/25")
    print(f"New requests planned: {len(pending)}")

    if not pending:
        return

    client = OpenAI(
        api_key=os.environ["QUBRID_API_KEY"],
        base_url=os.environ["QUBRID_BASE_URL"],
        timeout=90.0,
        max_retries=0,
    )

    with output.open("a", encoding="utf-8") as file:
        for index, task in enumerate(pending, start=1):
            start = time.perf_counter()

            prediction = generate_sql(
                client,
                model,
                generation_record(task, mode),
                schema,
            )

            prediction["signature"] = signature
            prediction["mode"] = mode

            file.write(json.dumps(prediction) + "\n")
            file.flush()

            print(
                f"[{index}/{len(pending)}] "
                f"{task['question_id']} | "
                f"tokens={prediction['total_tokens']} | "
                f"latency={prediction['latency_ms']}ms",
                flush=True,
            )

            if index < len(pending):
                time.sleep(max(0, REQUEST_INTERVAL - (time.perf_counter() - start)))

    print("Generation batch completed.")


def evaluate(mode):
    tasks = development_tasks()

    source = CACHE / f"business_{mode}_predictions.jsonl"
    output = CACHE / f"business_{mode}_results.jsonl"

    predictions = load_jsonl(source)
    indexed = {row["question_id"]: row for row in predictions}

    if len(indexed) != len(predictions):
        raise ValueError("Duplicate predictions")

    expected_ids = {task["question_id"] for task in tasks}

    if set(indexed) != expected_ids:
        raise ValueError("Full development predictions required")

    if any(row["mode"] != mode for row in predictions):
        raise ValueError("Prediction mode mismatch")

    models = {row["model"] for row in predictions}

    if len(models) != 1:
        raise ValueError("Mixed generation models")

    schema = get_schema(DATABASE) + "\n" + RELATIONSHIPS
    signature = experiment_signature(mode, next(iter(models)), schema)

    if any(row["signature"] != signature for row in predictions):
        raise ValueError("Experiment signature mismatch")

    results = []

    for task in tasks:
        qid = task["question_id"]
        prediction = indexed[qid]

        reference = execute_sql(
            DATABASE,
            task["reference_sql"],
            timeout=120.0,
        )

        if reference["status"] != "success":
            raise RuntimeError(f"Reference execution failed: {qid}")

        actual = execute_sql(
            DATABASE,
            prediction["predicted_sql"],
            timeout=30.0,
        )

        correct = actual["status"] == "success" and business_execution_match(
            actual["rows"],
            reference["rows"],
        )

        result = {
            "question_id": qid,
            "category": task["category"],
            "predicted_sql": prediction["predicted_sql"],
            "status": actual["status"],
            "correct": correct,
            "error": actual.get("error"),
            "execution_latency_ms": actual["latency_ms"],
            "signature": signature,
        }

        results.append(result)

        print(
            f"{qid} | {actual['status']} | correct={correct}",
            flush=True,
        )

    temporary = output.with_suffix(".tmp")

    temporary.write_text(
        "".join(json.dumps(row) + "\n" for row in results),
        encoding="utf-8",
    )

    temporary.replace(output)

    correct = sum(row["correct"] for row in results)
    executed = sum(row["status"] == "success" for row in results)

    print(
        json.dumps(
            {
                "mode": mode,
                "evaluated": len(results),
                "correct": correct,
                "execution_accuracy": 100 * correct / len(results),
                "execution_success": 100 * executed / len(results),
                "reference_errors": 0,
            },
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=("control", "semantic", "refined"),
        required=True,
    )

    parser.add_argument("--max-new", type=int, default=5)
    parser.add_argument("--evaluate", action="store_true")

    args = parser.parse_args()

    if not 1 <= args.max_new <= 25:
        parser.error("Max-new must be between 1 and 25")

    if args.evaluate:
        evaluate(args.mode)
    else:
        generate(args.mode, args.max_new)


if __name__ == "__main__":
    main()
