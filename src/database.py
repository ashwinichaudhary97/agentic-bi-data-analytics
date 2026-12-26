import sqlite3
import time
from contextlib import closing

TIMEOUT = 30.0
MAX_ROWS = 100_000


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

            columns = [column[0] for column in cursor.description]
            rows = cursor.fetchmany(MAX_ROWS + 1)

            if len(rows) > MAX_ROWS:
                raise ValueError("Result row limit exceeded")

        return {
            "status": "success",
            "columns": columns,
            "rows": rows,
            "latency_ms": (time.perf_counter() - start) * 1000,
        }

    except (sqlite3.Error, ValueError) as error:
        return {
            "status": ("timeout" if time.perf_counter() >= deadline else "error"),
            "error": str(error),
            "columns": [],
            "rows": [],
            "latency_ms": (time.perf_counter() - start) * 1000,
        }
