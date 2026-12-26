import re
from functools import lru_cache
from pathlib import Path

import yaml

CATALOGUE_PATH = Path(__file__).resolve().parents[1] / "config" / "business_metrics.yaml"


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


@lru_cache(maxsize=1)
def load_catalogue():
    catalogue = yaml.safe_load(CATALOGUE_PATH.read_text(encoding="utf-8-sig"))

    if catalogue["version"] != 1:
        raise ValueError("Unsupported metric catalogue version")

    return catalogue


def resolve_metrics(question):
    normalized = normalize(question)
    matches = []

    for metric_id, metric in load_catalogue()["metrics"].items():
        names = [
            metric_id,
            metric["name"],
            *metric["aliases"],
        ]

        for name in names:
            phrase = normalize(name)

            if not phrase:
                continue

            pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"

            for match in re.finditer(pattern, normalized):
                matches.append(
                    (
                        match.start(),
                        match.end(),
                        metric_id,
                    )
                )

    matches.sort(
        key=lambda item: (
            -(item[1] - item[0]),
            item[0],
            item[2],
        )
    )

    accepted = []

    for start, end, metric_id in matches:
        overlaps = any(
            start < other_end and end > other_start for other_start, other_end, _ in accepted
        )

        if not overlaps:
            accepted.append((start, end, metric_id))

    accepted.sort()

    return list(dict.fromkeys(metric_id for _, _, metric_id in accepted))


def get_metric(metric_id):
    metrics = load_catalogue()["metrics"]

    if metric_id not in metrics:
        raise ValueError(f"Unknown business metric: {metric_id}")

    return metrics[metric_id]


def supports_dimension(metric_id, dimension):
    return dimension in get_metric(metric_id)["dimensions"]


def build_semantic_context(question):
    catalogue = load_catalogue()
    resolved = resolve_metrics(question)

    lines = [
        "Approved business definitions:",
        f"Dataset: {catalogue['dataset']}",
        f"Currency: {catalogue['currency']}",
        "",
        "Global calculation rules:",
    ]

    lines.extend(f"- {rule}" for rule in catalogue["global_rules"])

    if not resolved:
        lines.extend(
            [
                "",
                "No approved metric matched the question.",
                "Do not invent a business definition.",
                "Use schema exploration or request clarification "
                "when the requested metric is ambiguous.",
            ]
        )
        return "\n".join(lines)

    for metric_id in resolved:
        metric = get_metric(metric_id)

        lines.extend(
            [
                "",
                f"Metric: {metric['name']} ({metric_id})",
                f"Definition: {metric['definition']}",
                f"Grain: {metric['grain']}",
                f"Unit: {metric['unit']}",
                f"Required tables: {', '.join(metric['tables'])}",
                f"Calculation rule: {metric['calculation']}",
                f"Filters: {'; '.join(metric['filters']) or 'None'}",
                f"Supported dimensions: {', '.join(metric['dimensions'])}",
            ]
        )

    lines.extend(
        [
            "",
            "Calculation rules are semantic specifications, "
            "not necessarily complete executable SQL.",
            "Use intermediate aggregations where required.",
            "Do not silently use unsupported dimensions.",
        ]
    )

    return "\n".join(lines)
