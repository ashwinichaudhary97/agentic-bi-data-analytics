import pytest

from src.semantics import (
    build_semantic_context,
    get_metric,
    load_catalogue,
    resolve_metrics,
    supports_dimension,
)


def test_catalogue():
    catalogue = load_catalogue()

    assert len(catalogue["metrics"]) == 14
    assert catalogue["currency"] == "BRL"


def test_metric_alias_resolution():
    assert resolve_metrics("What was our GMV in 2017?") == ["gross_merchandise_value"]


def test_multiple_metrics():
    assert resolve_metrics("Compare GMV and freight charges") == [
        "gross_merchandise_value",
        "freight_value",
    ]


def test_longest_phrase_resolution():
    assert resolve_metrics("Show delivered order count") == ["delivered_orders"]


def test_normalization_and_deduplication():
    assert resolve_metrics("Compare AOV with average order value") == ["average_order_value"]

    assert resolve_metrics("Show ON-TIME DELIVERY RATE") == ["on_time_delivery_rate"]


def test_unknown_metric():
    assert resolve_metrics("What is our profit margin?") == []

    with pytest.raises(ValueError, match="Unknown business metric"):
        get_metric("profit_margin")


def test_dimension_compatibility():
    assert supports_dimension("gross_merchandise_value", "product_category")
    assert not supports_dimension("total_payment_value", "product_category")


def test_semantic_context():
    context = build_semantic_context("Show GMV by month")

    assert "gross_merchandise_value" in context
    assert "SUM(order_items.price)" in context
    assert "orders.order_status = 'delivered'" in context
    assert "BRL" in context
    assert "order_item" in context

    unknown = build_semantic_context("What is our profit margin?")

    assert "No approved metric matched" in unknown
    assert "Do not invent" in unknown
