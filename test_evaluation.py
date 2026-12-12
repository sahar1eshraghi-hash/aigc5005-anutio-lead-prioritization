"""Tests for shared lead ranking, batching and evaluation."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from evaluation import (
    additional_signups_per_100,
    evaluate_scores,
    make_batches,
    pick_top,
    result_summary,
    review_capacity,
    validate_scores,
)
from olist_checkpoint import Lead


def make_leads(n: int = 100) -> list[Lead]:
    """Create deterministic synthetic leads."""
    return [
        Lead(
            mql_id=f"lead_{i:04d}",
            first_contact_date=date(2018, 3, 1) + timedelta(days=i // 10),
            landing_page_id="page_a",
            origin="organic_search",
            signup_30d=int(i % 5 == 0),
        )
        for i in range(n)
    ]


def positive_first_scores(rows):
    return {row.mql_id: float(row.signup_30d) for row in rows}


def negative_first_scores(rows):
    return {row.mql_id: float(1 - row.signup_30d) for row in rows}


@pytest.mark.parametrize(
    ("incoming", "expected"),
    [
        (0, 0),
        (1, 0),
        (4, 0),
        (5, 1),
        (50, 10),
        (65, 13),
        (98, 19),
        (100, 20),
    ],
)
def test_review_capacity(incoming, expected):
    assert review_capacity(incoming) == expected


@pytest.mark.parametrize("incoming", [-1, 101])
def test_invalid_incoming_count(incoming):
    with pytest.raises(ValueError):
        review_capacity(incoming)


@pytest.mark.parametrize("spots", [-1, 101])
def test_invalid_review_capacity(spots):
    with pytest.raises(ValueError):
        review_capacity(100, review_spots=spots)


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        review_capacity(100, batch_size=0)

    with pytest.raises(ValueError):
        make_batches(make_leads(), batch_size=0)


def test_custom_review_capacity():
    assert review_capacity(25, batch_size=50, review_spots=10) == 5


def test_chronological_batch_sizes():
    batches = make_batches(make_leads(265))

    assert [len(batch) for batch in batches] == [100, 100, 65]


def test_batch_order_is_deterministic():
    rows = make_leads(250)

    assert make_batches(rows) == make_batches(list(reversed(rows)))


def test_no_leads_lost_or_duplicated():
    rows = make_leads(265)
    batches = make_batches(rows)

    ids = [row.mql_id for batch in batches for row in batch]

    assert len(ids) == len(set(ids)) == 265
    assert set(ids) == {row.mql_id for row in rows}


def test_empty_batches():
    assert make_batches([]) == ()


def test_duplicate_ids_rejected():
    rows = make_leads(10)

    with pytest.raises(ValueError, match="Duplicate"):
        make_batches([*rows, rows[0]])


def test_blank_id_rejected():
    rows = make_leads(10)
    rows[0] = replace(rows[0], mql_id="")

    with pytest.raises(ValueError, match="Blank"):
        make_batches(rows)


def test_missing_scores_rejected():
    rows = make_leads(10)
    scores = positive_first_scores(rows)
    del scores[rows[0].mql_id]

    with pytest.raises(ValueError, match="Missing"):
        validate_scores(rows, scores)


def test_unknown_scores_rejected():
    rows = make_leads(10)
    scores = positive_first_scores(rows)
    scores["unknown"] = 0.5

    with pytest.raises(ValueError, match="Unexpected"):
        validate_scores(rows, scores)


@pytest.mark.parametrize(
    "invalid_score",
    [float("nan"), float("inf"), float("-inf")],
)
def test_nonfinite_scores_rejected(invalid_score):
    rows = make_leads(10)
    scores = positive_first_scores(rows)
    scores[rows[0].mql_id] = invalid_score

    with pytest.raises(ValueError, match="finite"):
        validate_scores(rows, scores)


def test_pick_top_selects_highest_scores():
    rows = make_leads(10)
    scores = {row.mql_id: float(i) for i, row in enumerate(rows)}

    selected = pick_top(rows, scores, 2)

    assert [row.mql_id for row in selected] == [
        "lead_0009",
        "lead_0008",
    ]


def test_ties_are_broken_by_lead_id():
    rows = list(reversed(make_leads(10)))
    scores = {row.mql_id: 0.5 for row in rows}

    selected = pick_top(rows, scores, 2)

    assert [row.mql_id for row in selected] == [
        "lead_0000",
        "lead_0001",
    ]


def test_zero_capacity():
    rows = make_leads(10)

    assert pick_top(rows, positive_first_scores(rows), 0) == ()


@pytest.mark.parametrize("capacity", [-1, 11])
def test_invalid_selection_capacity(capacity):
    rows = make_leads(10)

    with pytest.raises(ValueError, match="capacity"):
        pick_top(
            rows,
            positive_first_scores(rows),
            capacity,
        )


def test_duplicate_ids_rejected_during_ranking():
    rows = make_leads(10)
    duplicated = [*rows, rows[0]]

    with pytest.raises(ValueError, match="Duplicate"):
        pick_top(
            duplicated,
            positive_first_scores(duplicated),
            2,
        )


def test_perfect_ranking_metrics():
    rows = make_leads()

    result = evaluate_scores(
        "perfect",
        rows,
        positive_first_scores(rows),
    )

    assert result.incoming_leads == 100
    assert result.reviewed_leads == 20
    assert result.available_signups == 20
    assert result.captured_signups == 20
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.prevalence == pytest.approx(0.2)
    assert result.lift == pytest.approx(5.0)
    assert result.signups_per_100 == 20.0


def test_worst_ranking_metrics():
    rows = make_leads()

    result = evaluate_scores(
        "worst",
        rows,
        negative_first_scores(rows),
    )

    assert result.captured_signups == 0
    assert result.precision == 0.0
    assert result.recall == 0.0
    assert result.lift == 0.0


def test_partial_batch_evaluation():
    rows = make_leads(265)

    result = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    assert len(result.batches) == 3
    assert result.incoming_leads == 265
    assert result.reviewed_leads == 53

    assert [batch.review_slots for batch in result.batches] == [20, 20, 13]


def test_zero_review_slots():
    rows = make_leads(4)

    result = evaluate_scores(
        "small_batch",
        rows,
        positive_first_scores(rows),
    )

    assert result.reviewed_leads == 0
    assert result.precision == 0.0
    assert result.captured_signups == 0


def test_zero_available_signups():
    rows = [replace(row, signup_30d=0) for row in make_leads()]

    result = evaluate_scores(
        "no_positives",
        rows,
        positive_first_scores(rows),
    )

    assert result.recall == 0.0
    assert result.prevalence == 0.0
    assert result.lift == 0.0


def test_empty_evaluation_rejected():
    with pytest.raises(ValueError, match="empty"):
        evaluate_scores("candidate", [], {})


def test_blank_model_name_rejected():
    rows = make_leads()

    with pytest.raises(ValueError, match="blank"):
        evaluate_scores(
            "",
            rows,
            positive_first_scores(rows),
        )


def test_invalid_outcome_rejected():
    rows = make_leads()
    rows[0] = replace(rows[0], signup_30d=2)

    with pytest.raises(ValueError, match="binary"):
        evaluate_scores(
            "candidate",
            rows,
            positive_first_scores(rows),
        )


def test_additional_signups_per_100():
    rows = make_leads()

    candidate = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    baseline = evaluate_scores(
        "baseline",
        rows,
        negative_first_scores(rows),
    )

    assert additional_signups_per_100(candidate, baseline) == pytest.approx(20.0)


def test_negative_improvement():
    rows = make_leads()

    candidate = evaluate_scores(
        "candidate",
        rows,
        negative_first_scores(rows),
    )

    baseline = evaluate_scores(
        "baseline",
        rows,
        positive_first_scores(rows),
    )

    assert additional_signups_per_100(candidate, baseline) == pytest.approx(-20.0)


def test_different_populations_rejected():
    rows = make_leads()
    different = [replace(row, mql_id=f"other_{i}") for i, row in enumerate(rows)]

    candidate = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    baseline = evaluate_scores(
        "baseline",
        different,
        positive_first_scores(different),
    )

    with pytest.raises(ValueError, match="batches"):
        additional_signups_per_100(candidate, baseline)


def test_different_outcomes_rejected():
    rows = make_leads()
    changed = list(rows)

    changed[0] = replace(changed[0], signup_30d=0)
    changed[1] = replace(changed[1], signup_30d=1)

    candidate = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    baseline = evaluate_scores(
        "baseline",
        changed,
        positive_first_scores(changed),
    )

    with pytest.raises(ValueError, match="batches"):
        additional_signups_per_100(candidate, baseline)


def test_different_review_capacities_rejected():
    rows = make_leads()
    scores = positive_first_scores(rows)

    candidate = evaluate_scores("candidate", rows, scores)

    baseline = evaluate_scores(
        "baseline",
        rows,
        scores,
        review_spots=10,
    )

    with pytest.raises(ValueError, match="capacities"):
        additional_signups_per_100(candidate, baseline)


def test_different_incoming_counts_rejected():
    rows = make_leads()
    smaller = rows[:50]

    candidate = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    baseline = evaluate_scores(
        "baseline",
        smaller,
        positive_first_scores(smaller),
    )

    with pytest.raises(ValueError, match="counts"):
        additional_signups_per_100(candidate, baseline)


def test_different_batch_boundaries_rejected():
    rows = make_leads()
    scores = positive_first_scores(rows)

    candidate = evaluate_scores("candidate", rows, scores)

    baseline = evaluate_scores(
        "baseline",
        rows,
        scores,
        batch_size=50,
        review_spots=10,
    )

    with pytest.raises(ValueError, match="batches"):
        additional_signups_per_100(candidate, baseline)


def test_summary_contains_reporting_metrics():
    rows = make_leads()

    result = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    summary = result_summary(result)

    assert summary["model"] == "candidate"
    assert summary["incoming_leads"] == 100
    assert summary["reviewed_leads"] == 20
    assert summary["captured_signups"] == 20
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["signups_per_100"] == 20.0


def test_summary_does_not_expose_lead_ids():
    rows = make_leads()

    result = evaluate_scores(
        "candidate",
        rows,
        positive_first_scores(rows),
    )

    assert "lead_0000" not in str(result_summary(result))


def test_total_practice_review_capacity():
    fold_sizes = [250, 298, 265, 360]
    total = 0

    for size in fold_sizes:
        rows = make_leads(size)

        result = evaluate_scores(
            "candidate",
            rows,
            positive_first_scores(rows),
        )

        total += result.reviewed_leads

    assert total == 234
