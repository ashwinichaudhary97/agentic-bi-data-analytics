import pytest

from src.analytics import analyze_rows


def test_descriptive_statistics():
    output = analyze_rows(
        ["amount"],
        [(10,), (20,), (30,), (None,)],
        "summary",
        "amount",
    )["result"]

    assert output["count"] == 3
    assert output["missing_count"] == 1
    assert output["total"] == 60
    assert output["mean"] == 20
    assert output["median"] == 20
    assert output["population_stddev"] == pytest.approx(8.1649658)


def test_growth_preserves_period_order_and_zero_denominator():
    output = analyze_rows(
        ["month", "sales"],
        [
            ("2017-01", 100),
            ("2017-02", 120),
            ("2017-03", 0),
            ("2017-04", 50),
        ],
        "growth",
        "sales",
        label_column="month",
    )["result"]

    assert output["periods"][0]["growth_percent"] is None
    assert output["periods"][1]["growth_percent"] == pytest.approx(20)
    assert output["periods"][2]["growth_percent"] == -100
    assert output["periods"][3]["growth_percent"] is None


def test_contribution_analysis():
    output = analyze_rows(
        ["state", "sales"],
        [("SP", 60), ("RJ", 30), ("MG", 10)],
        "contribution",
        "sales",
        label_column="state",
    )["result"]

    assert output["total"] == 100
    assert output["groups"][0]["contribution_percent"] == 60
    assert sum(group["contribution_percent"] for group in output["groups"]) == pytest.approx(100)


def test_correlation_handles_missing_and_constant_values():
    output = analyze_rows(
        ["sales", "growth"],
        [(1, 2), (2, 4), (3, 6), (None, 8)],
        "correlation",
        "sales",
        comparison_column="growth",
    )["result"]

    assert output["coefficient"] == pytest.approx(1)
    assert output["paired_observations"] == 3
    assert output["missing_pairs"] == 1

    constant = analyze_rows(
        ["x", "y"],
        [(1, 2), (1, 3)],
        "correlation",
        "x",
        comparison_column="y",
    )["result"]

    assert constant["coefficient"] is None


def test_invalid_analytical_inputs_rejected():
    with pytest.raises(ValueError, match="ambiguous"):
        analyze_rows(
            ["amount", "amount"],
            [(10, 20)],
            "summary",
            "amount",
        )

    with pytest.raises(ValueError, match="numeric"):
        analyze_rows(
            ["amount"],
            [("invalid",)],
            "summary",
            "amount",
        )

    with pytest.raises(ValueError, match="unique"):
        analyze_rows(
            ["state", "amount"],
            [("SP", 10), ("SP", 20)],
            "contribution",
            "amount",
            label_column="state",
        )

    with pytest.raises(ValueError, match="Unsupported"):
        analyze_rows(
            ["amount"],
            [(10,)],
            "execute_code",
            "amount",
        )
