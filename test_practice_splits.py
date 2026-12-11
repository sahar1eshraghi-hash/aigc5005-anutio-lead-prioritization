"""Tests for chronological splitting and training fingerprints."""

from dataclasses import replace
from datetime import date

import pytest

from olist_checkpoint import Lead
from practice_splits import (
    FINAL_TEST_START,
    PRACTICE_PERIODS,
    build_manifest,
    build_practice_split,
    build_practice_splits,
    fingerprint,
    ordered_rows,
)


def make_lead(lead_id: str, contact: str, signup: int = 0) -> Lead:
    return Lead(
        mql_id=lead_id,
        first_contact_date=date.fromisoformat(contact),
        landing_page_id="page_a",
        origin="organic_search",
        signup_30d=signup,
    )


@pytest.fixture
def rows() -> list[Lead]:
    return [
        make_lead("old_negative", "2018-01-01"),
        make_lead("old_positive", "2018-01-02", 1),
        make_lead("eligible_boundary", "2018-01-29", 1),
        make_lead("excluded_boundary", "2018-01-30", 1),
        make_lead("march_a", "2018-03-01", 1),
        make_lead("march_b", "2018-03-07"),
        make_lead("march_c", "2018-03-08"),
        make_lead("march_d", "2018-03-15", 1),
        make_lead("march_e", "2018-03-22"),
        make_lead("march_f", "2018-03-31", 1),
        make_lead("april", "2018-04-01"),
        make_lead("may", "2018-05-01", 1),
    ]


def test_four_practice_folds(rows):
    splits = build_practice_splits(rows)

    assert len(splits) == 4
    assert [(s.start, s.end) for s in splits] == list(PRACTICE_PERIODS)


def test_strict_30_day_boundary(rows):
    split = build_practice_splits(rows)[0]
    ids = {row.mql_id for row in split.training}

    assert "eligible_boundary" in ids
    assert "excluded_boundary" not in ids


def test_training_windows_are_complete(rows):
    for split in build_practice_splits(rows):
        assert all((split.start - row.first_contact_date).days > 30 for row in split.training)


def test_scoring_period_boundaries(rows):
    split = build_practice_splits(rows)[0]
    ids = {row.mql_id for row in split.scoring}

    assert ids == {"march_a", "march_b"}
    assert "march_c" not in ids


def test_training_and_scoring_do_not_overlap(rows):
    for split in build_practice_splits(rows):
        train_ids = {row.mql_id for row in split.training}
        score_ids = {row.mql_id for row in split.scoring}

        assert train_ids.isdisjoint(score_ids)


def test_practice_scoring_folds_do_not_overlap(rows):
    ids = [row.mql_id for split in build_practice_splits(rows) for row in split.scoring]

    assert len(ids) == len(set(ids))
    assert len(ids) == 6


def test_final_test_is_excluded(rows):
    for split in build_practice_splits(rows):
        assert all(row.first_contact_date < FINAL_TEST_START for row in (*split.training, *split.scoring))


def test_practice_outcomes_mature_before_final_test(rows):
    for split in build_practice_splits(rows):
        assert all((FINAL_TEST_START - row.first_contact_date).days > 30 for row in split.scoring)


def test_training_history_expands(rows):
    splits = build_practice_splits(rows)

    for previous, current in zip(splits[:-1], splits[1:], strict=True):
        previous_ids = {row.mql_id for row in previous.training}
        current_ids = {row.mql_id for row in current.training}

        assert previous_ids <= current_ids


def test_ordering_is_deterministic():
    rows = [
        make_lead("b", "2018-01-01"),
        make_lead("c", "2018-01-02"),
        make_lead("a", "2018-01-01"),
    ]

    assert [row.mql_id for row in ordered_rows(rows)] == ["a", "b", "c"]


def test_fingerprint_is_order_independent(rows):
    assert fingerprint(rows) == fingerprint(list(reversed(rows)))


def test_fingerprint_changes_when_label_changes(rows):
    changed = [replace(rows[0], signup_30d=1), *rows[1:]]

    assert fingerprint(rows) != fingerprint(changed)


def test_fingerprint_changes_when_feature_changes(rows):
    changed = [replace(rows[0], origin="social"), *rows[1:]]

    assert fingerprint(rows) != fingerprint(changed)


def test_fingerprint_is_sha256(rows):
    digest = fingerprint(rows)

    assert len(digest) == 64
    assert int(digest, 16) >= 0


def test_duplicate_ids_are_rejected(rows):
    with pytest.raises(ValueError, match="Duplicate"):
        build_practice_splits([*rows, rows[0]])


def test_blank_id_is_rejected(rows):
    with pytest.raises(ValueError, match="Blank"):
        build_practice_splits([*rows, make_lead("", "2018-01-01")])


def test_invalid_period_is_rejected(rows):
    with pytest.raises(ValueError, match="precede"):
        build_practice_split(
            rows,
            date(2018, 3, 8),
            date(2018, 3, 1),
        )


def test_may_practice_is_rejected(rows):
    with pytest.raises(ValueError, match="final test"):
        build_practice_split(
            rows,
            date(2018, 5, 1),
            date(2018, 6, 1),
        )


def test_unmatured_practice_period_is_rejected(rows):
    with pytest.raises(ValueError, match="mature"):
        build_practice_split(
            rows,
            date(2018, 4, 1),
            date(2018, 5, 1),
        )


def test_empty_training_is_rejected():
    with pytest.raises(ValueError, match="training"):
        build_practice_split(
            [make_lead("march", "2018-03-01")],
            date(2018, 3, 1),
            date(2018, 3, 8),
        )


def test_empty_scoring_is_rejected(rows):
    with pytest.raises(ValueError, match="scoring"):
        build_practice_split(
            rows,
            date(2018, 2, 10),
            date(2018, 2, 11),
        )


def test_single_class_training_is_rejected(rows):
    negatives = [replace(row, signup_30d=0) for row in rows]

    with pytest.raises(ValueError, match="both outcome classes"):
        build_practice_splits(negatives)


def test_manifest_contains_exact_membership(rows):
    splits = build_practice_splits(rows)
    manifest = build_manifest(splits)

    for split, entry in zip(splits, manifest["folds"], strict=True):
        assert entry["training_ids"] == [r.mql_id for r in split.training]
        assert entry["scoring_ids"] == [r.mql_id for r in split.scoring]
        assert entry["training_fingerprint"] == split.training_fingerprint
        assert "may" not in entry["training_ids"]
        assert "may" not in entry["scoring_ids"]


def test_manifest_is_reproducible(rows):
    original = build_manifest(build_practice_splits(rows))
    reordered = build_manifest(build_practice_splits(list(reversed(rows))))

    assert original == reordered
