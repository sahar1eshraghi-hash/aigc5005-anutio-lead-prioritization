"""Tests for reserved final evaluation preparation."""

from dataclasses import replace
from datetime import date, timedelta

import pytest

import final_evaluation as final
from final_evaluation import (
    FinalPopulation,
    preparation_summary,
    prepare_final_population,
    validate_final_population,
    verify_olist_population,
)
from olist_checkpoint import Lead
from practice_splits import fingerprint


def make_lead(
    lead_id,
    contact_date,
    outcome=0,
):
    return Lead(
        mql_id=lead_id,
        first_contact_date=contact_date,
        landing_page_id="page_a",
        origin="source_a",
        signup_30d=outcome,
    )


def make_rows():
    """Synthetic data covering all chronological boundaries."""
    return [
        make_lead("history_1", date(2017, 6, 14), 0),
        make_lead("history_2", date(2018, 3, 30), 1),
        make_lead("history_3", date(2018, 3, 31), 0),
        make_lead("gap_1", date(2018, 4, 1), 1),
        make_lead("gap_2", date(2018, 4, 30), 0),
        make_lead("may_1", date(2018, 5, 1), 1),
        make_lead("may_2", date(2018, 5, 15), 0),
        make_lead("may_3", date(2018, 5, 31), 1),
        make_lead("future_1", date(2018, 6, 1), 0),
    ]


def make_population():
    return prepare_final_population(make_rows())


def make_scoring_rows(n):
    return tuple(
        make_lead(
            f"scoring_{i:05d}",
            date(2018, 5, 1) + timedelta(days=i % 31),
            i % 2,
        )
        for i in range(n)
    )


def test_valid_final_population():
    validate_final_population(make_population())


def test_historical_population_selected():
    population = make_population()

    assert {row.mql_id for row in population.training} == {
        "history_1",
        "history_2",
        "history_3",
    }


def test_reserved_may_population_selected():
    population = make_population()

    assert {row.mql_id for row in population.scoring} == {
        "may_1",
        "may_2",
        "may_3",
    }


def test_april_gap_excluded():
    population = make_population()

    selected = {row.mql_id for row in (population.training + population.scoring)}

    assert "gap_1" not in selected
    assert "gap_2" not in selected


def test_future_contacts_excluded():
    population = make_population()

    selected = {row.mql_id for row in (population.training + population.scoring)}

    assert "future_1" not in selected


def test_march_31_training_boundary_accepted():
    population = make_population()

    assert max(row.first_contact_date for row in population.training) == date(2018, 3, 31)


def test_april_1_training_boundary_rejected():
    population = make_population()

    immature = make_lead(
        "immature",
        date(2018, 4, 1),
        1,
    )

    population = replace(
        population,
        training=(*population.training, immature),
    )

    with pytest.raises(ValueError, match="Immature"):
        validate_final_population(population)


def test_may_training_rejected():
    population = make_population()

    invalid = make_lead(
        "invalid_training",
        date(2018, 5, 1),
        1,
    )

    population = replace(
        population,
        training=(*population.training, invalid),
    )

    with pytest.raises(ValueError, match="Immature"):
        validate_final_population(population)


@pytest.mark.parametrize(
    "contact_date",
    [
        date(2018, 4, 30),
        date(2018, 6, 1),
    ],
)
def test_scoring_outside_may_rejected(contact_date):
    population = make_population()

    invalid = make_lead(
        "invalid_scoring",
        contact_date,
    )

    population = replace(
        population,
        scoring=(*population.scoring, invalid),
    )

    with pytest.raises(ValueError, match="outside"):
        validate_final_population(population)


@pytest.mark.parametrize(
    "contact_date",
    [
        date(2018, 5, 1),
        date(2018, 5, 31),
    ],
)
def test_may_scoring_boundaries_accepted(contact_date):
    population = make_population()

    valid = make_lead(
        "valid_scoring",
        contact_date,
    )

    population = replace(
        population,
        scoring=(*population.scoring, valid),
    )

    validate_final_population(population)


@pytest.mark.parametrize(
    "field",
    ["training", "scoring"],
)
def test_empty_population_rejected(field):
    population = replace(
        make_population(),
        **{field: ()},
    )

    with pytest.raises(ValueError, match="Empty"):
        validate_final_population(population)


def test_duplicate_input_ids_rejected():
    rows = make_rows()

    with pytest.raises(ValueError, match="Duplicate"):
        prepare_final_population([*rows, rows[0]])


def test_duplicate_training_ids_rejected():
    population = make_population()

    population = replace(
        population,
        training=(
            *population.training,
            population.training[0],
        ),
    )

    with pytest.raises(ValueError, match="Duplicate training"):
        validate_final_population(population)


def test_duplicate_scoring_ids_rejected():
    population = make_population()

    population = replace(
        population,
        scoring=(
            *population.scoring,
            population.scoring[0],
        ),
    )

    with pytest.raises(ValueError, match="Duplicate scoring"):
        validate_final_population(population)


def test_blank_training_id_rejected():
    population = make_population()

    invalid = replace(
        population.training[0],
        mql_id=" ",
    )

    population = replace(
        population,
        training=(
            invalid,
            *population.training[1:],
        ),
    )

    with pytest.raises(ValueError, match="Blank training"):
        validate_final_population(population)


def test_blank_scoring_id_rejected():
    population = make_population()

    invalid = replace(
        population.scoring[0],
        mql_id=" ",
    )

    population = replace(
        population,
        scoring=(
            invalid,
            *population.scoring[1:],
        ),
    )

    with pytest.raises(ValueError, match="Blank scoring"):
        validate_final_population(population)


def test_overlapping_populations_rejected():
    population = make_population()

    overlapping = replace(
        population.scoring[0],
        mql_id=population.training[0].mql_id,
    )

    population = replace(
        population,
        scoring=(
            overlapping,
            *population.scoring[1:],
        ),
    )

    with pytest.raises(ValueError, match="overlap"):
        validate_final_population(population)


@pytest.mark.parametrize("outcome", [0, 1])
def test_single_class_training_rejected(outcome):
    population = make_population()

    population = replace(
        population,
        training=tuple(replace(row, signup_30d=outcome) for row in population.training),
    )

    with pytest.raises(ValueError, match="both outcome"):
        validate_final_population(population)


def test_invalid_training_label_rejected():
    population = make_population()

    invalid = replace(
        population.training[0],
        signup_30d=2,
    )

    population = replace(
        population,
        training=(
            invalid,
            *population.training[1:],
        ),
    )

    with pytest.raises(ValueError, match="both outcome"):
        validate_final_population(population)


def test_input_order_does_not_change_population():
    rows = make_rows()

    first = prepare_final_population(rows)
    second = prepare_final_population(list(reversed(rows)))

    assert first == second


def test_training_fingerprint_matches_shared_function():
    population = make_population()

    assert population.training_fingerprint == fingerprint(population.training)


def test_training_fingerprint_changes_with_outcome():
    population = make_population()

    changed = replace(
        population.training[0],
        signup_30d=1,
    )

    modified = replace(
        population,
        training=(
            changed,
            *population.training[1:],
        ),
    )

    assert modified.training_fingerprint != population.training_fingerprint


def test_training_fingerprint_independent_of_may_outcomes():
    population = make_population()

    modified = replace(
        population,
        scoring=tuple(
            replace(
                row,
                signup_30d=1 - row.signup_30d,
            )
            for row in population.scoring
        ),
    )

    assert modified.training_fingerprint == population.training_fingerprint


@pytest.mark.parametrize(
    ("incoming", "expected"),
    [
        (1, 0),
        (3, 0),
        (5, 1),
        (99, 19),
        (100, 20),
        (103, 20),
        (150, 30),
        (1303, 260),
    ],
)
def test_final_review_capacity(incoming, expected):
    population = FinalPopulation(
        training=make_population().training,
        scoring=make_scoring_rows(incoming),
    )

    assert population.review_slots == expected


@pytest.mark.parametrize(
    ("incoming", "expected"),
    [
        (1, 1),
        (50, 1),
        (51, 2),
        (100, 2),
        (101, 3),
        (1173, 24),
        (1303, 27),
    ],
)
def test_required_additional_signups(incoming, expected):
    population = FinalPopulation(
        training=make_population().training,
        scoring=make_scoring_rows(incoming),
    )

    assert population.required_additional_signups == expected


def test_preparation_summary_counts():
    summary = preparation_summary(make_population())

    assert summary["training_rows"] == 3
    assert summary["training_signups"] == 1
    assert summary["training_negatives"] == 2
    assert summary["reserved_test_rows"] == 3
    assert summary["total_review_slots"] == 0
    assert summary["required_additional_signups"] == 1


def test_preparation_summary_dates():
    summary = preparation_summary(make_population())

    assert summary["decision_date"] == "2018-05-01"
    assert summary["test_end_exclusive"] == "2018-06-01"
    assert summary["training_start"] == "2017-06-14"
    assert summary["training_end"] == "2018-03-31"


def test_preparation_summary_configuration():
    summary = preparation_summary(make_population())

    assert summary["window_days"] == 30
    assert summary["batch_size"] == 100
    assert summary["review_spots_per_full_batch"] == 20
    assert summary["partial_batch_policy"] == "floor"
    assert summary["success_target_per_100"] == 2


def test_summary_independent_of_may_outcomes():
    population = make_population()

    modified = replace(
        population,
        scoring=tuple(
            replace(
                row,
                signup_30d=1 - row.signup_30d,
            )
            for row in population.scoring
        ),
    )

    assert preparation_summary(population) == preparation_summary(modified)


def test_summary_does_not_export_test_metrics():
    summary = preparation_summary(make_population())

    prohibited = {
        "test_signups",
        "test_negatives",
        "available_signups",
        "captured_signups",
        "precision",
        "recall",
        "lift",
        "gain_per_100",
        "selected_ids",
        "scoring_ids",
    }

    assert prohibited.isdisjoint(summary)

    assert summary["final_test_executed_by_preparation"] is False


def test_summary_does_not_export_raw_ids():
    summary = preparation_summary(make_population())

    serialized = str(summary)

    for row in make_rows():
        assert row.mql_id not in serialized


@pytest.fixture
def verified_synthetic_population(monkeypatch):
    population = make_population()

    monkeypatch.setattr(
        final,
        "EXPECTED_TRAINING_ROWS",
        len(population.training),
    )

    monkeypatch.setattr(
        final,
        "EXPECTED_TRAINING_SIGNUPS",
        sum(row.signup_30d for row in population.training),
    )

    monkeypatch.setattr(
        final,
        "EXPECTED_TRAINING_FINGERPRINT",
        population.training_fingerprint,
    )

    monkeypatch.setattr(
        final,
        "EXPECTED_TEST_ROWS",
        len(population.scoring),
    )

    monkeypatch.setattr(
        final,
        "EXPECTED_REVIEW_SLOTS",
        population.review_slots,
    )

    return population


def test_verified_population_accepted(
    verified_synthetic_population,
):
    verify_olist_population(verified_synthetic_population)


@pytest.mark.parametrize(
    ("constant", "value", "message"),
    [
        (
            "EXPECTED_TRAINING_ROWS",
            999,
            "training row count",
        ),
        (
            "EXPECTED_TRAINING_SIGNUPS",
            999,
            "historical signup count",
        ),
        (
            "EXPECTED_TRAINING_FINGERPRINT",
            "incorrect_fingerprint",
            "fingerprint mismatch",
        ),
        (
            "EXPECTED_TEST_ROWS",
            999,
            "final-test row count",
        ),
        (
            "EXPECTED_REVIEW_SLOTS",
            999,
            "review capacity",
        ),
    ],
)
def test_unexpected_population_rejected(
    verified_synthetic_population,
    monkeypatch,
    constant,
    value,
    message,
):
    monkeypatch.setattr(final, constant, value)

    with pytest.raises(ValueError, match=message):
        verify_olist_population(verified_synthetic_population)


def test_real_olist_reference_constants():
    assert final.EXPECTED_TRAINING_ROWS == 5344
    assert final.EXPECTED_TRAINING_SIGNUPS == 314
    assert final.EXPECTED_TEST_ROWS == 1303
    assert final.EXPECTED_REVIEW_SLOTS == 260

    assert final.EXPECTED_TRAINING_FINGERPRINT == (
        "9ed591393a2b45d2bc57c81493347a554f36c6ba15405cad3316b50ed5ed94ce"
    )


def test_final_scorers_receive_only_intake_features():
    population = replace(make_population(), scoring=make_scoring_rows(10))
    calls = []

    def scorer(history, intake):
        assert history == population.training
        assert all(isinstance(row, final.IntakeLead) for row in intake)
        assert all(not hasattr(row, "signup_30d") for row in intake)
        calls.append(len(intake))
        return {row.mql_id: 0.5 for row in intake}

    model, rule = final.compare_final_scores(population, "model", scorer, "rule", scorer)
    assert calls == [10, 10]
    assert model.reviewed_leads == rule.reviewed_leads == 2
    assert model.batches[0].selected_ids == ("scoring_00000", "scoring_00001")
    assert model.captured_signups == rule.captured_signups == 1


def test_final_outcomes_read_only_after_both_scorers():
    calls = []

    class GuardedRow:
        def __init__(self, row):
            self.mql_id = row.mql_id
            self.first_contact_date = row.first_contact_date
            self.landing_page_id = row.landing_page_id
            self.origin = row.origin
            self._outcome = row.signup_30d

        @property
        def signup_30d(self):
            assert calls == ["model", "rule"]
            return self._outcome

    population = replace(make_population(), scoring=tuple(GuardedRow(r) for r in make_scoring_rows(10)))

    def model(history, intake):
        calls.append("model")
        return {r.mql_id: 1.0 for r in intake}

    def rule(history, intake):
        calls.append("rule")
        return {r.mql_id: 1.0 for r in intake}

    final.compare_final_scores(population, "model", model, "rule", rule)


def test_final_picks_independent_of_outcomes():
    population = replace(make_population(), scoring=make_scoring_rows(103))
    flipped = replace(
        population, scoring=tuple(replace(r, signup_30d=1 - r.signup_30d) for r in population.scoring)
    )

    def scorer(history, intake):
        return {r.mql_id: 0.5 for r in intake}

    first = final.compare_final_scores(population, "model", scorer, "rule", scorer)
    second = final.compare_final_scores(flipped, "model", scorer, "rule", scorer)
    for a, b in zip(first, second, strict=True):
        assert a.reviewed_leads == b.reviewed_leads == 20
        assert [x.selected_ids for x in a.batches] == [x.selected_ids for x in b.batches]


def test_final_rejects_missing_scores():
    def scorer(history, intake):
        return {}

    with pytest.raises(ValueError, match="Missing scores"):
        final.compare_final_scores(make_population(), "model", scorer, "rule", scorer)
