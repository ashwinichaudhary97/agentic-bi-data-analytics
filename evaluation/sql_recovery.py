import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from evaluation.evaluate import execute_sql
from evaluation.sql_baseline import (
    MAX_COMPLETION_TOKENS,
    REASONING_EFFORT,
    SYSTEM_PROMPT,
    extract_sql,
)

MAX_REPAIRS = 2
REQUEST_INTERVAL = 6.5

REPAIR_INSTRUCTION = (
    "The previous SQLite query failed to execute. "
    "Correct the SQL using the supplied schema and execution error. "
    "Return exactly one read-only SELECT or WITH query, without Markdown. "
    "Do not change the user's requested calculation."
)


def repair_prompt(record, schema, previous_sql, error):
    return (
        f"Database schema:\n{schema}\n\n"
        f"Question: {record['question']}\n"
        f"Evidence: {record.get('evidence') or 'None'}\n\n"
        f"Failed SQL:\n{previous_sql}\n\n"
        f"SQLite error:\n{error}\n\n"
        "Corrected SQL:"
    )


def recover_sql(
    initial_sql,
    execute,
    repair,
    *,
    max_repairs=MAX_REPAIRS,
):
    if not 0 <= max_repairs <= MAX_REPAIRS:
        raise ValueError("Invalid repair limit")

    current_sql = initial_sql
    attempts = []
    repair_requests = 0
    termination = None

    for attempt in range(max_repairs + 1):
        result = execute(current_sql)

        attempts.append(
            {
                "attempt": attempt,
                "sql": current_sql,
                "status": result["status"],
                "error": result.get("error"),
            }
        )

        if result["status"] == "success":
            termination = "executed"
            break

        error = (result.get("error") or "").lower()

        # Do not retry resource failures or security-policy violations.
        blocked = (
            result["status"] == "timeout"
            or "not authorized" in error
            or "authorization denied" in error
            or "prohibited" in error
            or "row limit exceeded" in error
            or "query did not return a result set" in error
        )

        if blocked:
            termination = "blocked"
            break

        if attempt >= max_repairs:
            termination = "repair_limit"
            break

        repair_requests += 1
        corrected = extract_sql(repair(current_sql, result.get("error", "Execution failed")))

        if not corrected or corrected == current_sql:
            termination = "no_change"
            break

        current_sql = corrected

    return {
        "predicted_sql": current_sql,
        "initial_sql": initial_sql,
        "execution_status": attempts[-1]["status"],
        "termination": termination,
        "repairs": len(attempts) - 1,
        "repair_requests": repair_requests,
        "attempts": attempts,
    }


def make_repair_call(client, model, record, schema, telemetry):
    def repair(previous_sql, error):
        start = time.perf_counter()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": REPAIR_INSTRUCTION
                    + "\n\n"
                    + repair_prompt(record, schema, previous_sql, error),
                },
            ],
            reasoning_effort=REASONING_EFFORT,
            max_completion_tokens=MAX_COMPLETION_TOKENS,
        )
        usage = response.usage
        telemetry.append(
            {
                "prompt_tokens": usage.prompt_tokens if usage else None,
                "completion_tokens": usage.completion_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                "finish_reason": response.choices[0].finish_reason,
            }
        )
        return response.choices[0].message.content or ""

    return repair


def main():
    import argparse

    from evaluation.evaluate import BIRD, DATA, load_jsonl
    from evaluation.schema_linking import get_linked_schema

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--predictions",
        type=Path,
        default=Path("data/cache/schema_linking_predictions.jsonl"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max-new", type=int, default=10)
    args = parser.parse_args()

    if not 1 <= args.limit <= 200 or args.max_new <= 0:
        parser.error("Invalid limit or max-new")

    splits = json.loads((DATA / "bird_splits.json").read_text(encoding="utf-8"))
    ids = splits["development"][: args.limit]
    records = {r["question_id"]: r for r in load_jsonl(BIRD / "mini_dev_sqlite.jsonl")}
    databases = {path.stem: path for path in BIRD.rglob("*.sqlite")}

    entries = load_jsonl(args.predictions)
    predictions = {r["question_id"]: r for r in entries}

    if len(entries) != len(predictions):
        raise ValueError("Duplicate input predictions")

    if not set(ids) <= predictions.keys():
        raise ValueError("Missing E02 predictions")

    if any(predictions[qid].get("schema_mode") != "linked" for qid in ids):
        raise ValueError("Expected E02 linked-schema predictions")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    previous = load_jsonl(args.output) if args.output.exists() else []
    completed = {r["question_id"] for r in previous}

    if len(previous) != len(completed) or not completed <= set(ids):
        raise ValueError("Invalid recovery cache")

    for row in previous:
        qid = row["question_id"]
        if row["initial_sql"] != predictions[qid]["predicted_sql"]:
            raise ValueError("Recovery cache does not match E02 SQL")

    pending = [qid for qid in ids if qid not in completed][: args.max_new]

    load_dotenv(".env")
    model = os.environ["QUBRID_MODEL"]

    if any(predictions[qid]["model"] != model for qid in ids):
        raise ValueError("E02 model differs from configured model")

    client = OpenAI(
        api_key=os.environ["QUBRID_API_KEY"],
        base_url=os.environ["QUBRID_BASE_URL"],
        timeout=90.0,
        max_retries=0,
    )

    print(f"Target: {len(ids)}")
    print(f"Cached: {len(completed)}")
    print(f"New questions: {len(pending)}")

    last_request = None
    requests_used = sum(r["repair_requests"] for r in previous)
    request_budget = 18

    with args.output.open("a", encoding="utf-8") as file:
        for index, qid in enumerate(pending, 1):
            record = records[qid]
            db = databases[record["db_id"]]
            initial_sql = predictions[qid]["predicted_sql"]
            schema = None
            telemetry = []

            def repair(sql, error):
                nonlocal schema, last_request, requests_used
                if requests_used >= request_budget:
                    raise RuntimeError("Repair request budget exhausted")
                if last_request is not None:
                    time.sleep(max(0, REQUEST_INTERVAL - (time.monotonic() - last_request)))
                if schema is None:
                    schema = get_linked_schema(
                        db,
                        record["question"],
                        record.get("evidence", ""),
                    )
                last_request = time.monotonic()
                requests_used += 1
                return make_repair_call(client, model, record, schema, telemetry)(sql, error)

            outcome = recover_sql(
                initial_sql,
                lambda sql: execute_sql(db, sql),
                repair,
            )

            row = {
                "question_id": qid,
                "db_id": record["db_id"],
                "model": model,
                "schema_mode": "linked",
                "repair_usage": telemetry,
                **outcome,
            }

            file.write(json.dumps(row) + "\n")
            file.flush()

            print(
                f"[{index}/{len(pending)}] Q{qid} | "
                f"{outcome['termination']} | "
                f"repairs={outcome['repairs']}",
                flush=True,
            )

    print("Recovery batch complete.")


if __name__ == "__main__":
    main()
