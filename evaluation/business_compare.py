import math
from collections import Counter, defaultdict

REL_TOL = 1e-9
ABS_TOL = 1e-6


def is_numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_match(actual, expected):
    if is_numeric(actual) and is_numeric(expected):
        if isinstance(actual, int) and isinstance(expected, int):
            return actual == expected

        return (
            math.isfinite(actual)
            and math.isfinite(expected)
            and math.isclose(
                actual,
                expected,
                rel_tol=REL_TOL,
                abs_tol=ABS_TOL,
            )
        )

    return type(actual) is type(expected) and actual == expected


def row_signature(row):
    return tuple(
        ("numeric", None) if is_numeric(value) else (type(value).__name__, value) for value in row
    )


def rows_match(actual, expected):
    return len(actual) == len(expected) and all(
        values_match(a, e) for a, e in zip(actual, expected, strict=True)
    )


def group_matches(actual, expected):
    if len(actual) != len(expected):
        return False

    if Counter(actual) == Counter(expected):
        return True

    candidates = [
        [index for index, reference in enumerate(expected) if rows_match(row, reference)]
        for row in actual
    ]

    if any(not matches for matches in candidates):
        return False

    owners = {}

    for start in sorted(
        range(len(actual)),
        key=lambda index: len(candidates[index]),
    ):
        queue = [start]
        visited = {start}
        parents = {}
        seen_references = set()
        found = False

        for current in queue:
            for reference in candidates[current]:
                if reference in seen_references:
                    continue

                seen_references.add(reference)
                owner = owners.get(reference)

                if owner is None:
                    owners[reference] = current

                    while current != start:
                        previous, previous_reference = parents[current]
                        owners[previous_reference] = previous
                        current = previous

                    found = True
                    break

                if owner not in visited:
                    visited.add(owner)
                    parents[owner] = (current, reference)
                    queue.append(owner)

            if found:
                break

        if not found:
            return False

    return True


def business_execution_match(actual, expected):
    if len(actual) != len(expected):
        return False

    actual_groups = defaultdict(list)
    expected_groups = defaultdict(list)

    for row in actual:
        row = tuple(row)
        actual_groups[row_signature(row)].append(row)

    for row in expected:
        row = tuple(row)
        expected_groups[row_signature(row)].append(row)

    if actual_groups.keys() != expected_groups.keys():
        return False

    return all(group_matches(actual_groups[key], expected_groups[key]) for key in expected_groups)
