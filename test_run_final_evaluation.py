"""Synthetic-only tests for final execution safeguards."""

from datetime import date

import pytest

from final_evaluation import FinalPopulation, compare_final_scores
from olist_checkpoint import Lead
from run_final_evaluation import reserve, summarize


def test_lock_refuses_second_execution(tmp_path):
    lock = tmp_path / "lock"
    result = tmp_path / "final.json"
    reserve(lock, result)
    with pytest.raises(FileExistsError):
        reserve(lock, result)


def test_existing_result_refuses_execution(tmp_path):
    result = tmp_path / "final.json"
    result.write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError):
        reserve(tmp_path / "lock", result)


def test_summary_uses_exact_integer_target():
    training = tuple(Lead(str(i), date(2018, 1, 1), "p", "o", i) for i in range(2))
    scoring = tuple(Lead(f"m{i:03}", date(2018, 5, 1), "p", "o", int(i < 20)) for i in range(100))
    population = FinalPopulation(training, scoring)
    model, rule = compare_final_scores(
        population,
        "logreg",
        lambda h, rows: {r.mql_id: -i for i, r in enumerate(rows)},
        "landing_page",
        lambda h, rows: {r.mql_id: i for i, r in enumerate(rows)},
    )
    summary = summarize(model, rule, population)
    assert summary["additional_captured_signups"] == 20
    assert summary["additional_signups_per_100"] == 20
    assert summary["target_met"] is True
