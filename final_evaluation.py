"""Prepare and validate the reserved final evaluation."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from evaluation import (
    BATCH_SIZE,
    REVIEW_SPOTS,
    BatchResult,
    EvaluationResult,
    additional_signups_per_100,
    make_batches,
    pick_top,
    review_capacity,
    validate_scores,
)
from olist_checkpoint import WINDOW_DAYS, Lead, load_leads
from practice_splits import (
    FINAL_TEST_END,
    FINAL_TEST_START,
    fingerprint,
    ordered_rows,
)

SUCCESS_TARGET = 2

EXPECTED_TRAINING_ROWS = 5344
EXPECTED_TRAINING_SIGNUPS = 314
EXPECTED_TEST_ROWS = 1303
EXPECTED_REVIEW_SLOTS = 260

EXPECTED_TRAINING_FINGERPRINT = "9ed591393a2b45d2bc57c81493347a554f36c6ba15405cad3316b50ed5ed94ce"


@dataclass(frozen=True)
class FinalPopulation:
    """Historical training and reserved final-test populations."""

    training: tuple[Lead, ...]
    scoring: tuple[Lead, ...]

    @property
    def training_fingerprint(self) -> str:
        return fingerprint(self.training)

    @property
    def review_slots(self) -> int:
        return sum(review_capacity(len(batch)) for batch in make_batches(self.scoring))

    @property
    def required_additional_signups(self) -> int:
        """Minimum integer improvement needed for the target."""
        return (SUCCESS_TARGET * len(self.scoring) + 99) // 100


def validate_final_population(
    population: FinalPopulation,
) -> None:
    """Validate chronological and population safeguards."""

    if not population.training:
        raise ValueError("Empty final training population")

    if not population.scoring:
        raise ValueError("Empty final scoring population")

    if any((FINAL_TEST_START - row.first_contact_date).days <= WINDOW_DAYS for row in population.training):
        raise ValueError("Immature final training outcomes")

    if any(not FINAL_TEST_START <= row.first_contact_date < FINAL_TEST_END for row in population.scoring):
        raise ValueError("Scoring row outside reserved period")

    training_ids = {row.mql_id for row in population.training}

    scoring_ids = {row.mql_id for row in population.scoring}

    if len(training_ids) != len(population.training):
        raise ValueError("Duplicate training IDs")

    if len(scoring_ids) != len(population.scoring):
        raise ValueError("Duplicate scoring IDs")

    if any(not lead_id.strip() for lead_id in training_ids):
        raise ValueError("Blank training ID")

    if any(not lead_id.strip() for lead_id in scoring_ids):
        raise ValueError("Blank scoring ID")

    if training_ids & scoring_ids:
        raise ValueError("Training and scoring overlap")

    if {row.signup_30d for row in population.training} != {0, 1}:
        raise ValueError("Training requires both outcome classes")


def prepare_final_population(
    rows: Sequence[Lead],
) -> FinalPopulation:
    """Reserve May and retain only mature historical training."""

    ids = [row.mql_id for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate lead IDs in input")

    training = tuple(
        ordered_rows([row for row in rows if (FINAL_TEST_START - row.first_contact_date).days > WINDOW_DAYS])
    )

    scoring = tuple(
        ordered_rows([row for row in rows if FINAL_TEST_START <= row.first_contact_date < FINAL_TEST_END])
    )

    population = FinalPopulation(
        training=training,
        scoring=scoring,
    )

    validate_final_population(population)

    return population


def verify_olist_population(
    population: FinalPopulation,
) -> None:
    """Check the previously verified Olist population."""

    validate_final_population(population)

    if len(population.training) != EXPECTED_TRAINING_ROWS:
        raise ValueError("Unexpected Olist training row count")

    training_signups = sum(row.signup_30d for row in population.training)

    if training_signups != EXPECTED_TRAINING_SIGNUPS:
        raise ValueError("Unexpected historical signup count")

    if population.training_fingerprint != EXPECTED_TRAINING_FINGERPRINT:
        raise ValueError("Final training fingerprint mismatch")

    if len(population.scoring) != EXPECTED_TEST_ROWS:
        raise ValueError("Unexpected Olist final-test row count")

    if population.review_slots != EXPECTED_REVIEW_SLOTS:
        raise ValueError("Unexpected final review capacity")


def preparation_summary(
    population: FinalPopulation,
) -> dict:
    """Return aggregate preparation metadata without test outcomes."""

    validate_final_population(population)

    training_signups = sum(row.signup_30d for row in population.training)

    full_batches, remainder = divmod(
        len(population.scoring),
        BATCH_SIZE,
    )

    return {
        "decision_date": FINAL_TEST_START.isoformat(),
        "test_end_exclusive": FINAL_TEST_END.isoformat(),
        "window_days": WINDOW_DAYS,
        "training_rows": len(population.training),
        "training_signups": training_signups,
        "training_negatives": (len(population.training) - training_signups),
        "training_start": min(row.first_contact_date for row in population.training).isoformat(),
        "training_end": max(row.first_contact_date for row in population.training).isoformat(),
        "training_fingerprint": (population.training_fingerprint),
        "reserved_test_rows": len(population.scoring),
        "batch_size": BATCH_SIZE,
        "review_spots_per_full_batch": REVIEW_SPOTS,
        "partial_batch_policy": "floor",
        "full_batches": full_batches,
        "partial_batch_rows": remainder,
        "total_review_slots": population.review_slots,
        "success_target_per_100": SUCCESS_TARGET,
        "required_additional_signups": (population.required_additional_signups),
        "final_test_executed_by_preparation": False,
    }


@dataclass(frozen=True, slots=True)
class IntakeLead:
    """Only information available at intake; no outcome attribute."""

    mql_id: str
    first_contact_date: date
    landing_page_id: str
    origin: str


FinalScorer = Callable[[tuple[Lead, ...], tuple[IntakeLead, ...]], Mapping[str, float]]


def compare_final_scores(
    population: FinalPopulation,
    model_name: str,
    model_scorer: FinalScorer,
    rule_name: str,
    rule_scorer: FinalScorer,
) -> tuple[EvaluationResult, EvaluationResult]:
    """Freeze both sets of picks before reading reserved outcomes.

    This is an evaluation primitive, not authorization to run the real holdout.
    """
    validate_final_population(population)
    if not model_name.strip() or not rule_name.strip() or model_name == rule_name:
        raise ValueError("Distinct nonblank method names required")
    intake = tuple(
        IntakeLead(row.mql_id, row.first_contact_date, row.landing_page_id, row.origin)
        for row in population.scoring
    )
    batches = make_batches(intake)

    def freeze(scorer: FinalScorer) -> tuple[tuple[str, ...], ...]:
        scores = dict(scorer(population.training, intake))
        validate_scores(intake, scores)
        return tuple(
            tuple(
                row.mql_id
                for row in pick_top(
                    batch,
                    {row.mql_id: scores[row.mql_id] for row in batch},
                    review_capacity(len(batch)),
                )
            )
            for batch in batches
        )

    model_picks = freeze(model_scorer)
    rule_picks = freeze(rule_scorer)

    # Outcomes are accessed only after both immutable selections exist.
    outcomes = {row.mql_id: row.signup_30d for row in population.scoring}
    if any(value not in (0, 1) for value in outcomes.values()):
        raise ValueError("Outcome labels must be binary")

    def evaluate(name: str, picks: tuple[tuple[str, ...], ...]) -> EvaluationResult:
        results = []
        for number, (batch, selected) in enumerate(zip(batches, picks, strict=True), start=1):
            ids = tuple(row.mql_id for row in batch)
            labels = tuple(outcomes[lead_id] for lead_id in ids)
            results.append(
                BatchResult(
                    batch_number=number,
                    incoming_leads=len(batch),
                    review_slots=review_capacity(len(batch)),
                    incoming_ids=ids,
                    incoming_labels=labels,
                    selected_ids=selected,
                    captured_signups=sum(outcomes[lead_id] for lead_id in selected),
                    available_signups=sum(labels),
                )
            )
        return EvaluationResult(name, tuple(results))

    model = evaluate(model_name, model_picks)
    rule = evaluate(rule_name, rule_picks)
    additional_signups_per_100(model, rule)
    return model, rule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "data_folder",
        type=Path,
    )

    args = parser.parse_args()

    rows, _ = load_leads(args.data_folder)

    population = prepare_final_population(rows)

    verify_olist_population(population)

    summary = preparation_summary(population)

    print("=" * 70)
    print("FINAL EVALUATION PREPARATION")
    print("=" * 70)

    print(json.dumps(summary, indent=2, sort_keys=True))

    print("\n[PASS] Historical training population verified")
    print("[PASS] Final training fingerprint verified")
    print("[PASS] Reserved test population verified")
    print("[PASS] Review capacity verified")

    print("\nNo final model has been selected by this command.")
    print("No final model has been trained by this command.")
    print("No May performance evaluation has been executed.")


if __name__ == "__main__":
    main()
