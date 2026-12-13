"""Tests for deterministic historical baseline comparisons."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from baselines import (
    BASELINE_NAMES,
    baseline_scores,
    combine_results,
    evaluate_baselines,
    random_scores,
    run_practice_baselines,
    strongest_simple_rule,
)
from evaluation import (
    additional_signups_per_100,
    evaluate_scores,
)
from olist_checkpoint import Lead
from practice_splits import PracticeSplit


def make_leads(
    n=100,
    prefix="lead",
    start=date(2018, 1, 1),
):
    return [
        Lead(
            mql_id=f"{prefix}_{i:04d}",
            first_contact_date=start + timedelta(days=i // 50),
            landing_page_id="page_a" if i % 2 == 0 else "page_b",
            origin="source_a" if i % 2 == 0 else "source_b",
            signup_30d=int(i % 2 == 0),
        )
        for i in range(n)
    ]


def make_split():
    training = make_leads(
        100,
        prefix="train",
        start=date(2018, 1, 1),
    )

    scoring = make_leads(
        100,
        prefix="score",
        start=date(2018, 3, 1),
    )

    return PracticeSplit(
        name="test_fold",
        start=date(2018, 3, 1),
        end=date(2018, 3, 8),
        training=tuple(training),
        scoring=tuple(scoring),
    )


def test_random_scores_reproducible():
    rows = make_leads()

    assert random_scores(rows) == random_scores(rows)


def test_random_scores_order_independent():
    rows = make_leads()

    assert random_scores(rows) == random_scores(list(reversed(rows)))


def test_random_seed_changes_scores():
    rows = make_leads()

    assert random_scores(rows, 5005) != random_scores(rows, 5006)


def test_random_scores_ignore_outcomes():
    rows = make_leads()

    changed = [replace(row, signup_30d=1 - row.signup_30d) for row in rows]

    assert random_scores(rows) == random_scores(changed)


def test_random_scores_cover_every_lead():
    rows = make_leads()
    scores = random_scores(rows)

    assert set(scores) == {row.mql_id for row in rows}
    assert all(0 <= score < 1 for score in scores.values())


def test_random_duplicate_ids_rejected():
    rows = make_leads()

    with pytest.raises(ValueError, match="Duplicate"):
        random_scores([*rows, rows[0]])


def test_empty_random_scores():
    assert random_scores([]) == {}


def test_all_baselines_returned():
    split = make_split()

    scores = baseline_scores(split)

    assert tuple(scores) == BASELINE_NAMES


def test_baseline_scores_cover_same_population():
    split = make_split()
    scores = baseline_scores(split)

    expected = {row.mql_id for row in split.scoring}

    for name in BASELINE_NAMES:
        assert set(scores[name]) == expected


def test_source_rule_uses_historical_rates():
    split = make_split()
    scores = baseline_scores(split)["source"]

    for row in split.scoring:
        expected = 1.0 if row.origin == "source_a" else 0.0
        assert scores[row.mql_id] == pytest.approx(expected)


def test_landing_page_rule_uses_historical_rates():
    split = make_split()
    scores = baseline_scores(split)["landing_page"]

    for row in split.scoring:
        expected = 1.0 if row.landing_page_id == "page_a" else 0.0

        assert scores[row.mql_id] == pytest.approx(expected)


def test_unseen_groups_use_overall_rate():
    split = make_split()

    unseen = replace(
        split.scoring[0],
        origin="unknown_source",
        landing_page_id="unknown_page",
    )

    split = replace(split, scoring=(unseen,))

    scores = baseline_scores(split)

    assert scores["source"][unseen.mql_id] == pytest.approx(0.5)

    assert scores["landing_page"][unseen.mql_id] == pytest.approx(0.5)


def test_small_groups_use_overall_rate():
    split = make_split()

    training = list(split.training)

    training[0] = replace(
        training[0],
        origin="rare_source",
        landing_page_id="rare_page",
    )

    scoring = replace(
        split.scoring[0],
        origin="rare_source",
        landing_page_id="rare_page",
    )

    split = replace(
        split,
        training=tuple(training),
        scoring=(scoring,),
    )

    scores = baseline_scores(split)

    assert scores["source"][scoring.mql_id] == pytest.approx(0.5)

    assert scores["landing_page"][scoring.mql_id] == pytest.approx(0.5)


def test_scoring_outcomes_do_not_affect_scores():
    split = make_split()

    changed = replace(
        split,
        scoring=tuple(replace(row, signup_30d=1 - row.signup_30d) for row in split.scoring),
    )

    assert baseline_scores(split) == baseline_scores(changed)


def test_immature_training_rows_rejected():
    split = make_split()

    immature = replace(
        split.training[0],
        first_contact_date=split.start - timedelta(days=30),
    )

    split = replace(
        split,
        training=(immature, *split.training[1:]),
    )

    with pytest.raises(ValueError, match="Immature"):
        baseline_scores(split)


def test_mature_training_boundary_accepted():
    split = make_split()

    mature = replace(
        split.training[0],
        first_contact_date=split.start - timedelta(days=31),
    )

    split = replace(
        split,
        training=(mature, *split.training[1:]),
    )

    assert baseline_scores(split)


def test_training_scoring_overlap_rejected():
    split = make_split()

    overlapping = replace(
        split.scoring[0],
        mql_id=split.training[0].mql_id,
    )

    split = replace(
        split,
        scoring=(overlapping, *split.scoring[1:]),
    )

    with pytest.raises(ValueError, match="overlap"):
        baseline_scores(split)


def test_scoring_outside_period_rejected():
    split = make_split()

    outside = replace(
        split.scoring[0],
        first_contact_date=split.end,
    )

    split = replace(
        split,
        scoring=(outside, *split.scoring[1:]),
    )

    with pytest.raises(ValueError, match="outside"):
        baseline_scores(split)


def test_final_test_overlap_rejected():
    split = replace(
        make_split(),
        end=date(2018, 5, 2),
    )

    with pytest.raises(ValueError, match="final test"):
        baseline_scores(split)


def test_all_baselines_use_same_review_capacity():
    results = evaluate_baselines(make_split())

    assert all(result.incoming_leads == 100 for result in results.values())

    assert all(result.reviewed_leads == 20 for result in results.values())


def test_baselines_use_identical_evaluation_populations():
    results = evaluate_baselines(make_split())

    for name in BASELINE_NAMES:
        additional_signups_per_100(
            results[name],
            results["random"],
        )


def test_historical_rules_capture_expected_signups():
    results = evaluate_baselines(make_split())

    assert results["source"].captured_signups == 20
    assert results["landing_page"].captured_signups == 20


def test_combined_results_use_pooled_counts():
    first = make_leads(100, prefix="first")
    second = make_leads(50, prefix="second")

    result_a = evaluate_scores(
        "source",
        first,
        {row.mql_id: float(row.signup_30d) for row in first},
    )

    result_b = evaluate_scores(
        "source",
        second,
        {row.mql_id: float(row.signup_30d) for row in second},
    )

    combined = combine_results(
        "source",
        [result_a, result_b],
    )

    assert combined.incoming_leads == 150
    assert combined.reviewed_leads == 30
    assert combined.captured_signups == 30
    assert combined.signups_per_100 == pytest.approx(20.0)


def test_combined_metrics_are_weighted():
    first = make_leads(100, prefix="first")
    second = make_leads(50, prefix="second")

    result_a = evaluate_scores(
        "source",
        first,
        {row.mql_id: float(row.signup_30d) for row in first},
    )

    result_b = evaluate_scores(
        "source",
        second,
        {row.mql_id: float(1 - row.signup_30d) for row in second},
    )

    combined = combine_results(
        "source",
        [result_a, result_b],
    )

    assert combined.captured_signups == 20
    assert combined.signups_per_100 == pytest.approx(100 * 20 / 150)


def test_combined_overlapping_populations_rejected():
    result = evaluate_baselines(make_split())["source"]

    with pytest.raises(ValueError, match="overlap"):
        combine_results("source", [result, result])


def test_empty_combination_rejected():
    with pytest.raises(ValueError, match="No fold"):
        combine_results("source", [])


def test_mixed_model_names_rejected():
    results = evaluate_baselines(make_split())

    with pytest.raises(ValueError, match="names"):
        combine_results(
            "source",
            [results["source"], results["random"]],
        )


def test_strongest_rule_prefers_source_on_tie():
    results = evaluate_baselines(make_split())

    assert strongest_simple_rule(results) == "source"


def test_strongest_rule_selects_landing_page():
    rows = make_leads()

    source = evaluate_scores(
        "source",
        rows,
        {row.mql_id: float(1 - row.signup_30d) for row in rows},
    )

    page = evaluate_scores(
        "landing_page",
        rows,
        {row.mql_id: float(row.signup_30d) for row in rows},
    )

    assert strongest_simple_rule({"source": source, "landing_page": page}) == "landing_page"


def test_strongest_rule_selects_source():
    rows = make_leads()

    source = evaluate_scores(
        "source",
        rows,
        {row.mql_id: float(row.signup_30d) for row in rows},
    )

    page = evaluate_scores(
        "landing_page",
        rows,
        {row.mql_id: float(1 - row.signup_30d) for row in rows},
    )

    assert strongest_simple_rule({"source": source, "landing_page": page}) == "source"


def test_practice_results_reproducible():
    split = make_split()

    assert run_practice_baselines([split]) == run_practice_baselines([split])


def test_practice_aggregation():
    first = make_split()

    second = replace(
        first,
        name="second_fold",
        start=date(2018, 3, 8),
        end=date(2018, 3, 15),
        scoring=tuple(
            make_leads(
                100,
                prefix="second",
                start=date(2018, 3, 8),
            )
        ),
    )

    per_fold, combined = run_practice_baselines([first, second])

    assert len(per_fold) == 2

    for result in combined.values():
        assert result.incoming_leads == 200
        assert result.reviewed_leads == 40


def test_practice_fold_order_independent():
    first = make_split()

    second = replace(
        first,
        name="second_fold",
        start=date(2018, 3, 8),
        end=date(2018, 3, 15),
        scoring=tuple(
            make_leads(
                100,
                prefix="second",
                start=date(2018, 3, 8),
            )
        ),
    )

    assert run_practice_baselines([first, second]) == run_practice_baselines([second, first])


def test_empty_practice_splits_rejected():
    with pytest.raises(ValueError, match="No practice"):
        run_practice_baselines([])


def test_duplicate_fold_names_rejected():
    split = make_split()

    with pytest.raises(ValueError, match="Duplicate"):
        run_practice_baselines([split, split])


def test_overlapping_practice_periods_rejected():
    first = make_split()

    second = replace(
        first,
        name="overlapping_fold",
    )

    with pytest.raises(ValueError, match="Overlapping"):
        run_practice_baselines([first, second])


@pytest.mark.parametrize(
    "contact_date",
    [date(2018, 4, 1), date(2018, 4, 20), date(2018, 4, 30)],
)
def test_baseline_rejects_immature_practice_outcomes(contact_date):
    original = make_split()
    split = replace(
        original,
        start=contact_date,
        end=contact_date + timedelta(days=1),
        scoring=tuple(replace(row, first_contact_date=contact_date) for row in original.scoring),
    )
    with pytest.raises(ValueError, match="Practice outcomes do not mature before final test"):
        baseline_scores(split)


def test_baseline_accepts_last_mature_practice_date():
    original = make_split()
    contact_date = date(2018, 3, 31)
    split = replace(
        original,
        start=contact_date,
        end=contact_date + timedelta(days=1),
        scoring=tuple(replace(row, first_contact_date=contact_date) for row in original.scoring),
    )
    scores = baseline_scores(split)
    assert set(scores) == set(BASELINE_NAMES)
    for model_scores in scores.values():
        assert set(model_scores) == {row.mql_id for row in split.scoring}


def test_baseline_rejects_invalid_practice_period():
    original = make_split()
    split = replace(original, end=original.start)
    with pytest.raises(ValueError, match="Invalid practice period"):
        baseline_scores(split)
