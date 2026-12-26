import argparse
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

DATA = Path("data")
BIRD = DATA / "raw/bird"
TIMEOUT = 30.0
REFERENCE_TIMEOUT = 120.0
MAX_ROWS = 100_000


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def execution_match(predicted, reference):
    """BIRD execution accuracy: unordered, distinct result-set equality."""
    return set(predicted) == set(reference)


def authorize(action, arg1, arg2, database, trigger):
    allowed = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }

    if action not in allowed:
        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_FUNCTION:
        if (arg2 or "").lower() == "load_extension":
            return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


def execute_sql(db_path, sql, timeout=TIMEOUT):
    start = time.perf_counter()
    deadline = start + timeout

    try:
        uri = db_path.resolve().as_uri() + "?mode=ro"

        with closing(sqlite3.connect(uri, uri=True)) as conn:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA trusted_schema = OFF")
            conn.set_authorizer(authorize)
            conn.set_progress_handler(
                lambda: int(time.perf_counter() >= deadline),
                1000,
            )

            cursor = conn.execute(sql)

            if cursor.description is None:
                raise ValueError("Query did not return a result set")

            rows = cursor.fetchmany(MAX_ROWS + 1)

            if len(rows) > MAX_ROWS:
                raise ValueError("Result row limit exceeded")

        return {
            "status": "success",
            "rows": rows,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }

    except (sqlite3.Error, ValueError) as error:
        return {
            "status": ("timeout" if time.perf_counter() >= deadline else "error"),
            "error": str(error),
            "rows": [],
            "latency_ms": (time.perf_counter() - start) * 1000,
        }


def evaluate_prediction(record, prediction, db_path):
    reference = execute_sql(db_path, record["SQL"], timeout=REFERENCE_TIMEOUT)

    result = {
        "question_id": record["question_id"],
        "db_id": record["db_id"],
        "difficulty": record["difficulty"],
        "predicted_sql": prediction,
        "reference_status": reference["status"],
    }

    if reference["status"] != "success":
        return {
            **result,
            "status": "reference_error",
            "correct": None,
            "error": reference.get("error"),
        }

    predicted = execute_sql(db_path, prediction)

    correct = predicted["status"] == "success" and execution_match(
        predicted["rows"], reference["rows"]
    )

    return {
        **result,
        "status": predicted["status"],
        "correct": correct,
        "latency_ms": round(predicted["latency_ms"], 2),
        "error": predicted.get("error"),
    }


def summarize(results):
    valid = [r for r in results if r["correct"] is not None]
    groups = defaultdict(list)

    for result in valid:
        groups[result["difficulty"]].append(result)

    def accuracy(rows):
        if not rows:
            return None
        return round(100 * sum(r["correct"] for r in rows) / len(rows), 2)

    return {
        "evaluated": len(results),
        "scorable": len(valid),
        "reference_errors": len(results) - len(valid),
        "correct": sum(r["correct"] for r in valid),
        "execution_accuracy": accuracy(valid),
        "execution_success": (
            round(
                100 * sum(r["status"] == "success" for r in valid) / len(valid),
                2,
            )
            if valid
            else None
        ),
        "difficulty": {
            name: {
                "count": len(rows),
                "execution_accuracy": accuracy(rows),
            }
            for name, rows in sorted(groups.items())
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split",
        choices=["development", "heldout"],
        default="development",
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--reference-check", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.reference_check == bool(args.predictions):
        parser.error("Choose reference-check or predictions, not both")

    if args.limit is not None and args.limit <= 0:
        parser.error("Limit must be positive")

    if args.split == "heldout" and args.reference_check:
        parser.error("Use development questions for reference checks")

    splits = json.loads((DATA / "bird_splits.json").read_text(encoding="utf-8"))

    records = {r["question_id"]: r for r in load_jsonl(BIRD / "mini_dev_sqlite.jsonl")}

    ids = splits[args.split]

    if args.limit is not None:
        ids = ids[: args.limit]

    databases = {path.stem: path for path in BIRD.rglob("*.sqlite")}

    if args.reference_check:
        predictions = {qid: records[qid]["SQL"] for qid in ids}
    else:
        entries = load_jsonl(args.predictions)
        predictions = {row["question_id"]: row["predicted_sql"] for row in entries}

        if len(predictions) != len(entries):
            raise ValueError("Duplicate prediction IDs")

        missing = set(ids) - predictions.keys()
        if missing:
            raise ValueError(f"Missing predictions: {sorted(missing)}")

    config = {
        "split": args.split,
        "reference_check": args.reference_check,
        "question_ids": ids,
        "predictions": [predictions[qid] for qid in ids],
        "timeout": TIMEOUT,
        "reference_timeout": REFERENCE_TIMEOUT,
        "max_rows": MAX_ROWS,
    }

    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    completed = {}

    if args.output.exists():
        for result in load_jsonl(args.output):
            if result["run_signature"] != signature:
                raise ValueError("Existing results belong to a different run")

            qid = result["question_id"]
            if qid not in ids or qid in completed:
                raise ValueError("Invalid cached question ID")

            completed[qid] = result

    print(f"Questions: {len(ids)}")
    print(f"Previously completed: {len(completed)}")

    with args.output.open("a", encoding="utf-8") as file:
        for index, qid in enumerate(ids, start=1):
            if qid in completed:
                continue

            record = records[qid]

            result = evaluate_prediction(
                record,
                predictions[qid],
                databases[record["db_id"]],
            )

            result["run_signature"] = signature
            file.write(json.dumps(result) + "\n")
            file.flush()
            completed[qid] = result

            print(
                f"[{index}/{len(ids)}] Q{qid} | {result['status']} | correct={result['correct']}",
                flush=True,
            )

    summary = summarize(list(completed.values()))

    print("\n========== EVALUATION SUMMARY ==========")
    print(json.dumps(summary, indent=2))

    if summary["reference_errors"]:
        raise SystemExit("Reference execution errors require review")


if __name__ == "__main__":
    main()
