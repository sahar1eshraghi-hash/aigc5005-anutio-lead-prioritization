"""Tests for shared chronological candidate model comparisons."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

from candidate_comparison import (
    compare_candidates,
    comparison_summary,
    evaluate_candidate,
    logistic_scores,
    pytorch_scores,
    tree_scores,
    validate_config,
    validate_practice_fold,
)
from evaluation import evaluate_scores
from olist_checkpoint import Lead
from practice_splits import PracticeSplit
from pytorch_model import load_config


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
    return PracticeSplit(
        name="test_fold",
        start=date(2018, 3, 1),
        end=date(2018, 3, 8),
        training=tuple(
            make_leads(
                prefix="training",
                start=date(2018, 1, 1),
            )
        ),
        scoring=tuple(
            make_leads(
                prefix="scoring",
                start=date(2018, 3, 1),
            )
        ),
    )


def feature_scorer(split):
    """Use intake features, never scoring outcomes."""
    return {row.mql_id: float(row.origin == "source_a") for row in split.scoring}


def reverse_scorer(split):
    return {row.mql_id: float(row.origin == "source_b") for row in split.scoring}


def test_shared_configuration_valid():
    validate_config(load_config())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 123),
        ("window_days", 29),
        ("batch_size", 50),
        ("review_spots", 25),
        ("final_test_start", "2018-06-01"),
    ],
)
def test_incompatible_configuration_rejected(key, value):
    config = load_config()
    config[key] = value

    with pytest.raises(ValueError, match=key):
        validate_config(config)


def test_missing_configuration_rejected():
    config = load_config()
    del config["seed"]

    with pytest.raises(ValueError, match="seed"):
        validate_config(config)


def test_valid_practice_fold():
    validate_practice_fold(make_split())


def test_invalid_period_rejected():
    split = make_split()
    split = replace(split, end=split.start)

    with pytest.raises(ValueError, match="Invalid practice"):
        validate_practice_fold(split)


def test_final_test_overlap_rejected():
    split = replace(
        make_split(),
        end=date(2018, 5, 2),
    )

    with pytest.raises(ValueError, match="final test"):
        validate_practice_fold(split)


def test_unmatured_practice_outcomes_rejected():
    split = replace(
        make_split(),
        end=date(2018, 4, 15),
    )

    with pytest.raises(ValueError, match="do not mature"):
        validate_practice_fold(split)


@pytest.mark.parametrize("field", ["training", "scoring"])
def test_empty_population_rejected(field):
    split = replace(make_split(), **{field: ()})

    with pytest.raises(ValueError, match="Empty"):
        validate_practice_fold(split)


def test_immature_training_rejected():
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
        validate_practice_fold(split)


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

    validate_practice_fold(split)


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
        validate_practice_fold(split)


def test_duplicate_training_ids_rejected():
    split = make_split()

    split = replace(
        split,
        training=(*split.training, split.training[0]),
    )

    with pytest.raises(ValueError, match="Duplicate training"):
        validate_practice_fold(split)


def test_duplicate_scoring_ids_rejected():
    split = make_split()

    split = replace(
        split,
        scoring=(*split.scoring, split.scoring[0]),
    )

    with pytest.raises(ValueError, match="Duplicate scoring"):
        validate_practice_fold(split)


def test_overlapping_populations_rejected():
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
        validate_practice_fold(split)


def test_single_class_training_rejected():
    split = make_split()

    split = replace(
        split,
        training=tuple(replace(row, signup_30d=0) for row in split.training),
    )

    with pytest.raises(ValueError, match="both outcome"):
        validate_practice_fold(split)


def test_candidate_scoring_labels_are_masked():
    split = make_split()

    def inspect_scorer(masked):
        assert all(row.signup_30d == 0 for row in masked.scoring)

        assert masked.training == split.training

        return feature_scorer(masked)

    result = evaluate_candidate(
        "candidate",
        split,
        inspect_scorer,
    )

    assert result.captured_signups == 20
    assert result.available_signups == 50

    # The original outcomes must remain unchanged.
    assert sum(row.signup_30d for row in split.scoring) == 50


@pytest.mark.parametrize(
    "name",
    ["", " ", "random", "source", "landing_page"],
)
def test_invalid_candidate_name_rejected(name):
    with pytest.raises(ValueError, match="Invalid candidate"):
        evaluate_candidate(
            name,
            make_split(),
            feature_scorer,
        )


def test_candidate_missing_scores_rejected():
    with pytest.raises(ValueError, match="Missing scores"):
        evaluate_candidate(
            "candidate",
            make_split(),
            lambda split: {},
        )


def test_candidate_extra_scores_rejected():
    def invalid_scorer(split):
        scores = feature_scorer(split)
        scores["unexpected_lead"] = 0.5
        return scores

    with pytest.raises(ValueError, match="Unexpected scores"):
        evaluate_candidate(
            "candidate",
            make_split(),
            invalid_scorer,
        )


def test_candidate_nonfinite_scores_rejected():
    def invalid_scorer(split):
        return {row.mql_id: float("nan") for row in split.scoring}

    with pytest.raises(ValueError, match="finite"):
        evaluate_candidate(
            "candidate",
            make_split(),
            invalid_scorer,
        )


def test_candidate_review_capacity():
    result = evaluate_candidate(
        "candidate",
        make_split(),
        feature_scorer,
    )

    assert result.incoming_leads == 100
    assert result.reviewed_leads == 20
    assert result.captured_signups == 20


def test_no_candidates_rejected():
    with pytest.raises(ValueError, match="No candidate"):
        compare_candidates([make_split()], {})


def test_no_folds_rejected():
    with pytest.raises(ValueError, match="No practice"):
        compare_candidates(
            [],
            {"candidate": feature_scorer},
        )


def test_multiple_candidates_supported():
    _, combined = compare_candidates(
        [make_split()],
        {
            "candidate_a": feature_scorer,
            "candidate_b": reverse_scorer,
        },
    )

    assert set(combined) == {
        "random",
        "source",
        "landing_page",
        "candidate_a",
        "candidate_b",
    }

    assert combined["candidate_a"].captured_signups == 20
    assert combined["candidate_b"].captured_signups == 0


def test_all_models_share_identical_batches():
    _, combined = compare_candidates(
        [make_split()],
        {"candidate": feature_scorer},
    )

    reference = combined["random"]

    for result in combined.values():
        assert result.incoming_leads == reference.incoming_leads
        assert result.reviewed_leads == reference.reviewed_leads

        for actual, expected in zip(
            result.batches,
            reference.batches,
            strict=True,
        ):
            assert actual.incoming_ids == expected.incoming_ids
            assert actual.incoming_labels == expected.incoming_labels
            assert actual.review_slots == expected.review_slots


def test_multiple_fold_aggregation():
    first = make_split()

    second = replace(
        first,
        name="second_fold",
        start=date(2018, 3, 8),
        end=date(2018, 3, 15),
        scoring=tuple(
            make_leads(
                prefix="second_scoring",
                start=date(2018, 3, 8),
            )
        ),
    )

    per_fold, combined = compare_candidates(
        [second, first],
        {"candidate": feature_scorer},
    )

    assert list(per_fold) == ["test_fold", "second_fold"]

    for result in combined.values():
        assert result.incoming_leads == 200
        assert result.reviewed_leads == 40

    assert combined["candidate"].captured_signups == 40


def test_comparison_reproducible():
    split = make_split()

    candidates = {"candidate": feature_scorer}

    assert compare_candidates([split], candidates) == compare_candidates([split], candidates)


def test_comparison_summary_uses_strongest_rule():
    _, combined = compare_candidates(
        [make_split()],
        {"candidate": reverse_scorer},
    )

    summaries = {row["model"]: row for row in comparison_summary(combined)}

    assert summaries["candidate"]["baseline"] == "source"

    assert summaries["candidate"]["gain_per_100"] == pytest.approx(-20.0)

    assert not summaries["candidate"]["meets_practice_target"]


@pytest.mark.parametrize(
    ("captured", "expected"),
    [
        (11, False),
        (12, True),
        (13, True),
    ],
)
def test_success_target_boundary(captured, expected):
    rows = make_leads()

    positive = [row for row in rows if row.signup_30d == 1]

    negative = [row for row in rows if row.signup_30d == 0]

    def result_with_count(name, count):
        selected = {row.mql_id for row in (positive[:count] + negative[: 20 - count])}

        return evaluate_scores(
            name,
            rows,
            {row.mql_id: float(row.mql_id in selected) for row in rows},
        )

    results = {
        "source": result_with_count("source", 10),
        "landing_page": result_with_count("landing_page", 9),
        "candidate": result_with_count("candidate", captured),
    }

    summaries = {row["model"]: row for row in comparison_summary(results)}

    assert summaries["candidate"]["meets_practice_target"] is expected


def test_pytorch_real_training_smoke():
    split = make_split()
    config = load_config()

    # Keep the automated smoke test fast.
    # Real practice runs retain the configured 300 epochs.
    config["pytorch"]["epochs"] = 2

    scores = pytorch_scores(split, config)

    assert set(scores) == {row.mql_id for row in split.scoring}

    assert all(0 <= score <= 1 for score in scores.values())


def test_pytorch_seeded_training_reproducible():
    split = make_split()
    config = load_config()
    config["pytorch"]["epochs"] = 2

    first = pytorch_scores(split, config)
    second = pytorch_scores(split, config)

    assert first.keys() == second.keys()

    for lead_id in first:
        assert first[lead_id] == pytest.approx(
            second[lead_id],
            abs=1e-7,
        )


@pytest.mark.parametrize("scorer", [logistic_scores, tree_scores])
def test_sklearn_candidate_scores(scorer):
    split = make_split()
    scores = scorer(split)
    assert set(scores) == {row.mql_id for row in split.scoring}
    assert all(0 <= value <= 1 for value in scores.values())
    assert scores == scorer(split)
    flipped = replace(
        split, scoring=tuple(replace(row, signup_30d=1 - row.signup_30d) for row in split.scoring)
    )
    assert scores == scorer(flipped)


@pytest.mark.parametrize("scorer", [logistic_scores, tree_scores])
def test_sklearn_candidate_rejects_immature_training(scorer):
    split = make_split()
    row = replace(split.training[0], first_contact_date=split.start - timedelta(days=30))
    with pytest.raises(ValueError, match="Immature"):
        scorer(replace(split, training=(row, *split.training[1:])))


def test_all_six_methods_share_budget():
    config = load_config()
    config["pytorch"]["epochs"] = 2
    split = make_split()
    split = replace(split, scoring=split.scoring[:98])
    _, combined = compare_candidates(
        [split],
        {
            "logreg": logistic_scores,
            "tree_d3": tree_scores,
            "pytorch": lambda fold: pytorch_scores(fold, config),
        },
    )
    assert len(combined) == 6
    assert all(result.reviewed_leads == 19 for result in combined.values())
