import json
from pathlib import Path
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool

from src.analytics import Operation, analyze_rows
from src.database import execute_sql
from src.schema_context import get_enriched_schema
from src.schema_linking import get_linked_schema
from src.semantic_refinement import build_refined_context

MAX_OBSERVATION_ROWS = 50


def build_tools(
    db_path: Path,
    *,
    business_semantics: bool = False,
    python_analytics: bool = False,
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
            "columns": result.get("columns", []),
            "row_count": len(rows),
            "rows": rows[:MAX_OBSERVATION_ROWS],
            "truncated": len(rows) > MAX_OBSERVATION_ROWS,
            "latency_ms": result.get("latency_ms"),
            "error": result.get("error"),
        }

        if python_analytics and result["status"] == "success":
            observation["_analysis_rows"] = rows

        return json.dumps(
            observation,
            ensure_ascii=False,
            default=str,
        )

    @tool
    def analyze_query_result(
        query_id: str,
        operation: Operation,
        value_column: str,
        query_results: Annotated[dict, InjectedToolArg],
        label_column: str | None = None,
        comparison_column: str | None = None,
    ) -> str:
        """Analyze a previously executed SQL result.
        Supported operations: summary, growth, contribution and correlation.
        Growth requires SQL rows ordered chronologically.
        Use actual column names returned by execute_query.
        Do not supply raw data or executable Python code.
        """
        source = query_results.get(query_id)

        if source is None:
            return json.dumps(
                {
                    "status": "error",
                    "error": "Unknown or unavailable query identifier",
                }
            )

        try:
            result = analyze_rows(
                source["columns"],
                source["rows"],
                operation,
                value_column,
                label_column=label_column,
                comparison_column=comparison_column,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            return json.dumps(
                {
                    "status": "error",
                    "error": str(exc),
                }
            )

        return json.dumps(
            {
                "status": "success",
                "source_query_id": query_id,
                **result,
            },
            ensure_ascii=False,
            allow_nan=False,
        )

    tools = [
        inspect_schema,
        find_relevant_schema,
        execute_query,
    ]

    if business_semantics:
        tools.append(resolve_business_metrics)

    if python_analytics:
        tools.append(analyze_query_result)

    return tools
