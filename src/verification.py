import json
import math

REL_TOL = 1e-9
ABS_TOL = 1e-6


def resolve_sql_value(source, row_index, column):
    columns = source["columns"]
    rows = source["rows"]

    if (
        isinstance(row_index, bool)
        or not isinstance(row_index, int)
        or not 0 <= row_index < len(rows)
    ):
        raise ValueError("Invalid SQL evidence row index")

    if not isinstance(column, str) or columns.count(column) != 1:
        raise ValueError("Missing or ambiguous evidence column")

    return rows[row_index][columns.index(column)]


def resolve_analysis_value(source, path):
    if not isinstance(path, list) or not path or len(path) > 8:
        raise ValueError("Invalid analytical evidence path")

    value = source["result"]

    for part in path:
        if isinstance(value, dict) and isinstance(part, str):
            if part not in value:
                raise ValueError("Unknown analytical evidence key")

            value = value[part]

        elif isinstance(value, list) and isinstance(part, int) and not isinstance(part, bool):
            if not 0 <= part < len(value):
                raise ValueError("Invalid analytical evidence index")

            value = value[part]

        else:
            raise ValueError("Invalid analytical evidence path")

    return value


def resolve_claim(claim, query_results, analytical_results):
    source_id = claim.get("source_id")

    if not isinstance(source_id, str):
        raise ValueError("Evidence identifier is required")

    if source_id in query_results:
        return resolve_sql_value(
            query_results[source_id],
            claim.get("row_index"),
            claim.get("column"),
        )

    matches = [
        analysis for analysis in analytical_results if analysis.get("analysis_id") == source_id
    ]

    if len(matches) == 1:
        return resolve_analysis_value(
            matches[0],
            claim.get("path"),
        )

    raise ValueError("Unknown or ambiguous evidence identifier")


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def compare_claim(actual, expected, precision=None):
    if not numeric(actual) or not numeric(expected):
        raise ValueError("Claim and evidence must be finite numeric values")

    if precision is not None:
        if isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 6:
            raise ValueError("Precision must be between 0 and 6")

        expected = round(expected, precision)

    if isinstance(expected, int):
        return actual == expected

    return math.isclose(
        actual,
        expected,
        rel_tol=REL_TOL,
        abs_tol=ABS_TOL,
    )


def verify_numeric_claim(claim, query_results, analytical_results):
    try:
        expected = resolve_claim(
            claim,
            query_results,
            analytical_results,
        )

        verified = compare_claim(
            claim.get("value"),
            expected,
            claim.get("precision"),
        )

        return {
            "verified": verified,
            "source_id": claim.get("source_id"),
            "claimed_value": claim.get("value"),
            "evidence_value": expected,
            "error": None if verified else "Numerical mismatch",
        }

    except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
        return {
            "verified": False,
            "source_id": claim.get("source_id"),
            "claimed_value": claim.get("value"),
            "evidence_value": None,
            "error": str(exc),
        }


def verify_claims(claims, query_results, analytical_results):
    if not isinstance(claims, list) or not 1 <= len(claims) <= 500:
        raise ValueError("Expected between 1 and 500 numerical claims")

    if any(not isinstance(claim, dict) for claim in claims):
        raise ValueError("Claims must be structured objects")

    results = [
        verify_numeric_claim(
            claim,
            query_results,
            analytical_results,
        )
        for claim in claims
    ]

    verified = sum(result["verified"] for result in results)

    return {
        "verified": verified == len(results),
        "total_claims": len(results),
        "verified_claims": verified,
        "rejected_claims": len(results) - verified,
        "results": results,
    }


def verify_final_answer(answer, query_results, analytical_results):
    text = answer.strip()

    if text.startswith("```") and text.endswith("```"):
        text = "\n".join(text.splitlines()[1:-1])

    try:
        payload = json.loads(text)

        if not isinstance(payload, dict) or set(payload) != {"claims"}:
            raise ValueError("Expected an object containing only claims")

        claims = payload["claims"]

        report = verify_claims(
            claims,
            query_results,
            analytical_results,
        )

    except (ValueError, TypeError) as exc:
        return {
            "verified": False,
            "total_claims": 0,
            "verified_claims": 0,
            "rejected_claims": 0,
            "results": [],
            "error": str(exc),
            "answer": "Insufficient verified numerical evidence.",
        }

    if not report["verified"]:
        return {
            **report,
            "answer": "Unable to verify the numerical answer against its evidence.",
        }

    lines = [
        "**Verified numerical results**",
        "",
        "| Metric / location | Value | Evidence |",
        "|---|---:|---|",
    ]

    for claim, result in zip(claims, report["results"], strict=True):
        source_id = claim["source_id"]
        value = result["evidence_value"]

        if source_id in query_results:
            source = query_results[source_id]
            row = source["rows"][claim["row_index"]]
            column = claim["column"]

            context = [
                f"{name}: {item}"
                for name, item in zip(source["columns"], row, strict=True)
                if isinstance(item, str) and name != column
            ]

            label = column

            if context:
                label += " (" + "; ".join(context) + ")"

            elif len(source["rows"]) > 1:
                label += f" (row {claim['row_index'] + 1})"

        else:
            label = ".".join(str(part) for part in claim["path"])

        label = (
            label.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("|", "&#124;")
            .replace("\n", " ")
            .replace("\r", " ")
        )

        precision = claim.get("precision")

        if precision is not None:
            displayed = f"{value:,.{precision}f}"
        elif isinstance(value, int):
            displayed = f"{value:,}"
        else:
            displayed = str(value)

        lines.append(f"| {label} | {displayed} | {source_id} |")

    return {
        **report,
        "answer": "\n".join(lines),
    }
