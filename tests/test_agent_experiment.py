import json

import pytest

from evaluation.agent_experiment import (
    build_question,
    select_final_sql,
    summarize,
)


def test_final_sql_selection():
    sql = "SELECT COUNT(*) FROM sales"

    assert (
        select_final_sql(
            json.dumps({"final_query_id": "query_1"}),
            [sql],
        )
        == sql
    )


def test_unknown_query_id_rejected():
    assert (
        select_final_sql(
            '{"final_query_id": "query_100"}',
            ["SELECT 1"],
        )
        is None
    )


def test_intermediate_query_not_cherry_picked():
    queries = ["SELECT 1", "SELECT 2"]

    assert (
        select_final_sql(
            '{"final_query_id": "query_2"}',
            queries,
        )
        == "SELECT 2"
    )


@pytest.mark.parametrize(
    "answer",
    [
        "The answer is 10",
        '{"final_query_id": null}',
        '{"final_query_id": 123}',
        '{"wrong_key": "query_1"}',
        "[]",
        '{"final_query_id": "query_0"}',
        '{"final_query_id": "query_-1"}',
        '{"final_query_id": "query_01"}',
        '{"final_sql": "SELECT 1"}',
    ],
)
def test_invalid_final_answers_rejected(answer):
    assert (
        select_final_sql(
            answer,
            ["SELECT 1"],
        )
        is None
    )


def test_original_sql_preserved():
    sql = "SELECT  1;"

    assert (
        select_final_sql(
            '{"final_query_id": "query_1"}',
            [sql],
        )
        == sql
    )


def test_gold_sql_not_in_prompt():
    record = {
        "question": "How many orders?",
        "evidence": "Count distinct orders.",
        "SQL": "PRIVATE_REFERENCE_SQL",
    }

    prompt = build_question(record)

    assert record["question"] in prompt
    assert record["evidence"] in prompt
    assert record["SQL"] not in prompt


def test_comparative_summary():
    common = {
        "status": "success",
        "model_calls": 3,
        "total_tokens": 100,
        "usage_missing": 0,
        "runtime_seconds": 10,
    }

    results = [
        {
            **common,
            "correct": True,
            "baseline_correct": False,
        },
        {
            **common,
            "correct": False,
            "baseline_correct": True,
        },
    ]

    summary = summarize(results)

    assert summary["agent_accuracy"] == 0.5
    assert summary["baseline_accuracy"] == 0.5
    assert summary["improvements"] == 1
    assert summary["regressions"] == 1
    assert summary["model_calls"] == 6
