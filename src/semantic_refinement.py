import re

from src.semantics import (
    build_semantic_context,
    get_metric,
    load_catalogue,
    resolve_metrics,
)

OUTPUT_CONTRACT = """
SQL generation requirements:
- Return exactly the metrics and dimensions requested by the question.
- Supported dimensions are optional capabilities, not required output columns.
- Without an explicitly requested breakdown, return an overall aggregate.
- Do not add intermediate counts, dimensions or diagnostic columns to the final result.
- Preserve the requested column order.
- Keep full calculation precision; do not round unless explicitly requested.
- Use textual YYYY labels for purchase years and YYYY-MM labels for purchase months.
- Distinguish calendar-date comparisons from elapsed-time calculations.
- For calendar-date comparisons, use SQLite date() on both operands.
- For elapsed durations, use julianday() differences.
- Apply metric-specific filters only to the corresponding metric.
- When combining metrics, preserve their independent calculation grains.
- Do not substitute payment amounts or freight for merchandise value.
""".strip()


def resolve_dependencies(metric_ids):
    catalogue = load_catalogue()["metrics"]
    visited = set(metric_ids)
    dependencies = []

    def visit(metric_id):
        metric = get_metric(metric_id)

        tokens = set(
            re.findall(
                r"[a-z_][a-z_0-9]*",
                metric["calculation"].lower(),
            )
        )

        for dependency in sorted(tokens & set(catalogue)):
            if dependency in visited:
                continue

            visited.add(dependency)
            dependencies.append(dependency)
            visit(dependency)

    for metric_id in metric_ids:
        visit(metric_id)

    return dependencies


def build_refined_context(question):
    metric_ids = resolve_metrics(question)
    dependencies = resolve_dependencies(metric_ids)

    sections = [
        build_semantic_context(question),
        OUTPUT_CONTRACT,
    ]

    if dependencies:
        lines = [
            "Dependent metric definitions:",
            "Use these definitions inside the requested calculations.",
            "Do not return dependency metrics as additional output columns.",
        ]

        for metric_id in dependencies:
            metric = get_metric(metric_id)

            lines.extend(
                [
                    f"Dependency: {metric_id}",
                    f"Definition: {metric['definition']}",
                    f"Calculation: {metric['calculation']}",
                    f"Grain: {metric['grain']}",
                    "Filters: " + ("; ".join(metric["filters"]) or "None"),
                ]
            )

        sections.append("\n".join(lines))

    return "\n\n".join(sections)
