from src.verification import verify_claims


def test_verify_sql_evidence():
    queries = {
        "query_1": {
            "columns": ["delivered_orders", "average_order_value"],
            "rows": [(96478, 137.04158575)],
        },
    }

    result = verify_claims(
        [
            {
                "source_id": "query_1",
                "row_index": 0,
                "column": "delivered_orders",
                "value": 96478,
            },
            {
                "source_id": "query_1",
                "row_index": 0,
                "column": "average_order_value",
                "value": 137.04,
                "precision": 2,
            },
        ],
        queries,
        [],
    )

    assert result["verified"] is True
    assert result["verified_claims"] == 2


def test_verify_nested_analytical_evidence():
    analyses = [
        {
            "analysis_id": "analysis_1",
            "result": {
                "periods": [
                    {
                        "period": "2017-02",
                        "growth_percent": 120.4,
                    }
                ]
            },
        }
    ]

    result = verify_claims(
        [
            {
                "source_id": "analysis_1",
                "path": ["periods", 0, "growth_percent"],
                "value": 120.4,
            }
        ],
        {},
        analyses,
    )

    assert result["verified"] is True


def test_reject_incorrect_and_unsupported_claims():
    queries = {
        "query_1": {
            "columns": ["orders"],
            "rows": [(99441,)],
        }
    }

    result = verify_claims(
        [
            {
                "source_id": "query_1",
                "row_index": 0,
                "column": "orders",
                "value": 99999,
            },
            {
                "source_id": "query_99",
                "row_index": 0,
                "column": "orders",
                "value": 99441,
            },
            {
                "source_id": "query_1",
                "row_index": -1,
                "column": "orders",
                "value": 99441,
            },
        ],
        queries,
        [],
    )

    assert result["verified"] is False
    assert result["rejected_claims"] == 3
