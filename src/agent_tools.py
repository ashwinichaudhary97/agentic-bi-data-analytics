import json
from pathlib import Path

from langchain_core.tools import tool

from evaluation.evaluate import execute_sql
from evaluation.schema_context import get_enriched_schema
from evaluation.schema_linking import get_linked_schema
from src.semantic_refinement import build_refined_context

MAX_OBSERVATION_ROWS = 50


def build_tools(
    db_path: Path,
    *,
    business_semantics: bool = False,
    sql_timeout: float = 30.0,
):
    db_path = Path(db_path).resolve()

    if not db_path.is_file():
        raise FileNotFoundError(db_path)

    @tool
    def inspect_schema() -> str:
        """Inspect database tables, columns, descriptions and relationships."""
        return get_enriched_schema(db_path)

    @tool
    def find_relevant_schema(question: str) -> str:
        """Find schema and database values relevant to an analytical question."""
        return get_linked_schema(db_path, question)

    @tool
    def resolve_business_metrics(question: str) -> str:
        """Retrieve approved business metric definitions and calculation rules."""
        return build_refined_context(question)

    @tool
    def execute_query(sql: str) -> str:
        """Execute a read-only SQLite query and observe its results or errors."""
        result = execute_sql(
            db_path,
            sql,
            timeout=sql_timeout,
        )

        rows = result.get("rows") or []

        observation = {
            "status": result["status"],
            "row_count": len(rows),
            "rows": rows[:MAX_OBSERVATION_ROWS],
            "truncated": len(rows) > MAX_OBSERVATION_ROWS,
            "latency_ms": result.get("latency_ms"),
            "error": result.get("error"),
        }

        return json.dumps(
            observation,
            ensure_ascii=False,
            default=str,
        )

    tools = [
        inspect_schema,
        find_relevant_schema,
        execute_query,
    ]

    if business_semantics:
        tools.append(resolve_business_metrics)

    return tools
