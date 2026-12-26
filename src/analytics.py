import math
import statistics
from typing import Literal

Operation = Literal["summary", "growth", "contribution", "correlation"]

MAX_ANALYSIS_ROWS = 100_000
MAX_GROUPED_RESULTS = 500


def column_index(columns, name):
    if columns.count(name) != 1:
        raise ValueError(f"Missing or ambiguous column: {name}")

    return columns.index(name)


def numeric_value(value):
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("Analysis requires numeric values")

    if not math.isfinite(value):
        raise ValueError("Non-finite numeric value")

    return value


def validate_rows(columns, rows):
    if not columns:
        raise ValueError("Column metadata is required")

    if not rows:
        raise ValueError("No rows available for analysis")

    if len(rows) > MAX_ANALYSIS_ROWS:
        raise ValueError("Analysis row limit exceeded")

    if any(len(row) != len(columns) for row in rows):
        raise ValueError("Inconsistent result row shape")


def descriptive_statistics(values):
    valid = [value for value in values if value is not None]

    if not valid:
        raise ValueError("No numeric observations")

    return {
        "count": len(valid),
        "missing_count": len(values) - len(valid),
        "total": math.fsum(valid),
        "mean": statistics.fmean(valid),
        "median": statistics.median(valid),
        "minimum": min(valid),
        "maximum": max(valid),
        "population_stddev": statistics.pstdev(valid),
    }


def validate_groups(labels, values):
    if len(labels) > MAX_GROUPED_RESULTS:
        raise ValueError("Aggregate data before requesting grouped analysis")

    if any(isinstance(label, bool) or not isinstance(label, (str, int)) for label in labels):
        raise ValueError("Invalid or missing group labels")

    if len(set(labels)) != len(labels):
        raise ValueError("Group labels must be unique")

    if any(value is None for value in values):
        raise ValueError("Grouped analysis contains missing values")


def period_growth(labels, values):
    validate_groups(labels, values)

    if len(values) < 2:
        raise ValueError("Growth requires at least two periods")

    results = []

    for index, (label, value) in enumerate(zip(labels, values, strict=True)):
        previous = values[index - 1] if index else None

        change = (
            100.0 * (value - previous) / previous
            if previous is not None and previous != 0
            else None
        )

        results.append(
            {
                "period": label,
                "value": value,
                "growth_percent": change,
            }
        )

    return {
        "periods": results,
        "ordering": "input_row_order",
        "undefined_growth": "first period or zero previous value",
    }


def contribution_analysis(labels, values):
    validate_groups(labels, values)

    if any(value < 0 for value in values):
        raise ValueError("Contribution requires non-negative values")

    total = math.fsum(values)

    return {
        "total": total,
        "groups": [
            {
                "group": label,
                "value": value,
                "contribution_percent": (100.0 * value / total if total != 0 else None),
            }
            for label, value in zip(labels, values, strict=True)
        ],
    }


def correlation_analysis(first, second):
    pairs = [(a, b) for a, b in zip(first, second, strict=True) if a is not None and b is not None]

    if len(pairs) < 2:
        raise ValueError("Correlation requires at least two complete pairs")

    x, y = zip(*pairs)

    if len(set(x)) == 1 or len(set(y)) == 1:
        coefficient = None
    else:
        coefficient = statistics.correlation(x, y)

    return {
        "method": "pearson",
        "coefficient": coefficient,
        "paired_observations": len(pairs),
        "missing_pairs": len(first) - len(pairs),
        "interpretation": "Correlation does not establish causation",
    }


def analyze_rows(
    columns,
    rows,
    operation: Operation,
    value_column,
    *,
    label_column=None,
    comparison_column=None,
):
    validate_rows(columns, rows)

    if operation not in ("summary", "growth", "contribution", "correlation"):
        raise ValueError("Unsupported analytical operation")

    index = column_index(columns, value_column)

    values = [numeric_value(row[index]) for row in rows]

    if operation == "summary":
        result = descriptive_statistics(values)

    elif operation == "correlation":
        other_index = column_index(columns, comparison_column)

        other_values = [numeric_value(row[other_index]) for row in rows]

        result = correlation_analysis(values, other_values)

    else:
        label_index = column_index(columns, label_column)
        labels = [row[label_index] for row in rows]

        if operation == "growth":
            result = period_growth(labels, values)
        else:
            result = contribution_analysis(labels, values)

    return {
        "operation": operation,
        "value_column": value_column,
        "label_column": label_column,
        "comparison_column": comparison_column,
        "input_rows": len(rows),
        "result": result,
    }
