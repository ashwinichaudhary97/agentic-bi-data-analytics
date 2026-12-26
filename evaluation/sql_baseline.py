import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from evaluation.evaluate import BIRD, DATA, load_jsonl
from evaluation.schema_context import get_enriched_schema
from evaluation.schema_linking import get_linked_schema

SYSTEM_PROMPT = (
    "You are a SQLite SQL expert. Generate a single read-only SQL query "
    "that answers the question using the supplied database schema and evidence. "
    "Return only SQL, without explanations or Markdown."
)

REASONING_EFFORT = "medium"
MAX_COMPLETION_TOKENS = 4096
REQUEST_INTERVAL = 6.5


@lru_cache(maxsize=16)
def get_schema(db_path):
    uri = db_path.resolve().as_uri() + "?mode=ro"

    with closing(sqlite3.connect(uri, uri=True)) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()

        schema = []

        for (table,) in tables:
            columns = conn.execute(
                "SELECT name, type FROM pragma_table_info(?)",
                (table,),
            ).fetchall()

            fields = ", ".join(f'"{name}" {dtype}' for name, dtype in columns)

            schema.append(f'Table "{table}": {fields}')

    return "\n".join(schema)


def build_prompt(record, schema):
    return (
        f"Database schema:\n{schema}\n\n"
        f"Question: {record['question']}\n"
        f"Evidence: {record.get('evidence') or 'None'}\n\n"
        "SQL:"
    )


def extract_sql(content):
    sql = (content or "").strip()

    if sql.startswith("```") and sql.endswith("```"):
        sql = sql.split("\n", 1)[-1][:-3].strip()

    return sql


def generate_sql(client, model, record, schema):
    start = time.perf_counter()

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(record, schema)},
        ],
        reasoning_effort=REASONING_EFFORT,
        max_completion_tokens=MAX_COMPLETION_TOKENS,
    )

    latency = time.perf_counter() - start
    choice = response.choices[0]
    usage = response.usage

    return {
        "question_id": record["question_id"],
        "db_id": record["db_id"],
        "predicted_sql": extract_sql(choice.message.content),
        "model": model,
        "finish_reason": choice.finish_reason,
        "latency_ms": round(latency * 1000, 2),
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--max-new", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--schema-mode",
        choices=("baseline", "enriched", "linked"),
        default="baseline",
    )
    args = parser.parse_args()

    if not 1 <= args.limit <= 200:
        parser.error("Limit must be between 1 and 200")

    if args.max_new <= 0:
        parser.error("Max-new must be positive")

    load_dotenv(".env")

    model = os.environ["QUBRID_MODEL"]

    client = OpenAI(
        api_key=os.environ["QUBRID_API_KEY"],
        base_url=os.environ["QUBRID_BASE_URL"],
        timeout=90.0,
        max_retries=0,
    )

    splits = json.loads((DATA / "bird_splits.json").read_text(encoding="utf-8"))

    ids = splits["development"][: args.limit]

    records = {r["question_id"]: r for r in load_jsonl(BIRD / "mini_dev_sqlite.jsonl")}

    databases = {path.stem: path for path in BIRD.rglob("*.sqlite")}

    args.output.parent.mkdir(parents=True, exist_ok=True)

    schema_provider = get_schema if args.schema_mode == "baseline" else get_enriched_schema

    completed = set()

    if args.output.exists():
        for row in load_jsonl(args.output):
            qid = row["question_id"]

            if qid in completed or qid not in splits["development"]:
                raise ValueError("Invalid cached prediction ID")

            if row["model"] != model:
                raise ValueError("Cached predictions use a different model")

            if row.get("schema_mode", "baseline") != args.schema_mode:
                raise ValueError("Cached predictions use a different schema mode")

            completed.add(qid)

    pending = [qid for qid in ids if qid not in completed]
    pending = pending[: args.max_new]

    print(f"Schema mode: {args.schema_mode}")
    print(f"Target questions: {len(ids)}")
    print(f"Previously completed: {len(set(ids) & completed)}")
    print(f"New API requests planned: {len(pending)}")

    with args.output.open("a", encoding="utf-8") as file:
        for index, qid in enumerate(pending, start=1):
            start = time.perf_counter()
            record = records[qid]

            result = generate_sql(
                client,
                model,
                record,
                get_linked_schema(
                    databases[record["db_id"]],
                    record["question"],
                    record.get("evidence", ""),
                )
                if args.schema_mode == "linked"
                else schema_provider(databases[record["db_id"]]),
            )

            result["schema_mode"] = args.schema_mode
            file.write(json.dumps(result) + "\n")
            file.flush()

            print(
                f"[{index}/{len(pending)}] Q{qid} | "
                f"finish={result['finish_reason']} | "
                f"tokens={result['total_tokens']} | "
                f"latency={result['latency_ms']}ms",
                flush=True,
            )

            if index < len(pending):
                elapsed = time.perf_counter() - start
                time.sleep(max(0, REQUEST_INTERVAL - elapsed))

    print("Prediction batch completed.")


if __name__ == "__main__":
    main()
