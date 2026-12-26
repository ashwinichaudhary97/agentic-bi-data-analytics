from src.semantic_refinement import (
    build_refined_context,
    resolve_dependencies,
)


def test_metric_dependency_expansion():
    dependencies = resolve_dependencies(["average_order_value"])

    assert "gross_merchandise_value" in dependencies
    assert "delivered_orders" in dependencies


def test_dependency_deduplication():
    dependencies = resolve_dependencies(
        [
            "average_order_value",
            "gross_merchandise_value",
        ]
    )

    assert "gross_merchandise_value" not in dependencies
    assert len(dependencies) == len(set(dependencies))


def test_refined_context_includes_dependencies():
    context = build_refined_context("Show average order value by month")

    assert "Dependency: gross_merchandise_value" in context
    assert "Dependency: delivered_orders" in context
    assert "SUM(order_items.price)" in context


def test_refined_context_output_contract():
    context = build_refined_context("What is our cancellation rate?")

    assert "optional capabilities" in context
    assert "overall aggregate" in context
    assert "do not round" in context
    assert "SQLite date()" in context
