from evaluation.business_compare import business_execution_match


def test_row_order_independent():
    assert business_execution_match(
        [("SP", 100), ("RJ", 200)],
        [("RJ", 200), ("SP", 100)],
    )


def test_floating_point_tolerance():
    assert business_execution_match(
        [(137.04158600001,)],
        [(137.04158600002,)],
    )

    assert not business_execution_match(
        [(137.05,)],
        [(137.04,)],
    )


def test_missing_and_extra_rows():
    assert not business_execution_match(
        [(1,)],
        [(1,), (2,)],
    )

    assert not business_execution_match(
        [(1,), (2,)],
        [(1,)],
    )


def test_column_order():
    assert not business_execution_match(
        [(100, "SP")],
        [("SP", 100)],
    )


def test_duplicate_multiplicity():
    assert not business_execution_match(
        [(1,), (1,), (2,)],
        [(1,), (2,), (2,)],
    )


def test_null_and_text_values():
    assert business_execution_match(
        [(None, "SP")],
        [(None, "SP")],
    )

    assert not business_execution_match(
        [(0, "SP")],
        [(None, "SP")],
    )

    assert not business_execution_match(
        [("sp",)],
        [("SP",)],
    )


def test_numeric_matching_without_greedy_failure():
    assert business_execution_match(
        [(0.0000008,), (0.0,)],
        [(0.0,), (0.0000015,)],
    )
