"""Shared ranking, batching and evaluation for lead prioritization."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from olist_checkpoint import Lead

BATCH_SIZE = 100
REVIEW_SPOTS = 20
RANDOM_SEED = 5005


@dataclass(frozen=True)
class BatchResult:
    batch_number: int
    incoming_leads: int
    review_slots: int
    incoming_ids: tuple[str, ...]
    incoming_labels: tuple[int, ...]
    selected_ids: tuple[str, ...]
    captured_signups: int
    available_signups: int


@dataclass(frozen=True)
class EvaluationResult:
    model_name: str
    batches: tuple[BatchResult, ...]

    @property
    def incoming_leads(self) -> int:
        return sum(b.incoming_leads for b in self.batches)

    @property
    def reviewed_leads(self) -> int:
        return sum(b.review_slots for b in self.batches)

    @property
    def captured_signups(self) -> int:
        return sum(b.captured_signups for b in self.batches)

    @property
    def available_signups(self) -> int:
        return sum(b.available_signups for b in self.batches)

    @property
    def precision(self) -> float:
        if not self.reviewed_leads:
            return 0.0
        return self.captured_signups / self.reviewed_leads

    @property
    def recall(self) -> float:
        if not self.available_signups:
            return 0.0
        return self.captured_signups / self.available_signups

    @property
    def prevalence(self) -> float:
        if not self.incoming_leads:
            return 0.0
        return self.available_signups / self.incoming_leads

    @property
    def lift(self) -> float:
        if not self.prevalence:
            return 0.0
        return self.precision / self.prevalence

    @property
    def signups_per_100(self) -> float:
        if not self.incoming_leads:
            return 0.0
        return 100 * self.captured_signups / self.incoming_leads


def make_batches(
    rows: Sequence[Lead],
    batch_size: int = BATCH_SIZE,
) -> tuple[tuple[Lead, ...], ...]:
    """Create deterministic chronological batches."""
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    ids = [row.mql_id for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate lead IDs")

    if any(not lead_id.strip() for lead_id in ids):
        raise ValueError("Blank lead ID")

    ordered = sorted(
        rows,
        key=lambda row: (row.first_contact_date, row.mql_id),
    )

    return tuple(tuple(ordered[i : i + batch_size]) for i in range(0, len(ordered), batch_size))


def review_capacity(
    incoming_leads: int,
    batch_size: int = BATCH_SIZE,
    review_spots: int = REVIEW_SPOTS,
) -> int:
    """Scale capacity proportionally, rounding down."""
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if not 0 <= review_spots <= batch_size:
        raise ValueError("Invalid review capacity")

    if not 0 <= incoming_leads <= batch_size:
        raise ValueError("Invalid incoming lead count")

    return incoming_leads * review_spots // batch_size


def validate_scores(
    rows: Sequence[Lead],
    scores: Mapping[str, float],
) -> None:
    """Require one finite score for every incoming lead."""
    expected = {row.mql_id for row in rows}
    if len(expected) != len(rows):
        raise ValueError("Duplicate lead IDs")

    if any(not lead_id.strip() for lead_id in expected):
        raise ValueError("Blank lead ID")
    supplied = set(scores)

    if expected - supplied:
        raise ValueError("Missing scores for incoming leads")

    if supplied - expected:
        raise ValueError("Unexpected scores for unknown leads")

    if any(not math.isfinite(score) for score in scores.values()):
        raise ValueError("Scores must be finite")


def pick_top(
    rows: Sequence[Lead],
    scores: Mapping[str, float],
    capacity: int,
) -> tuple[Lead, ...]:
    """Select highest scores, breaking ties by lead ID."""
    if not 0 <= capacity <= len(rows):
        raise ValueError("Invalid selection capacity")

    validate_scores(rows, scores)

    ranked = sorted(
        rows,
        key=lambda row: (-scores[row.mql_id], row.mql_id),
    )

    return tuple(ranked[:capacity])


def evaluate_scores(
    model_name: str,
    rows: Sequence[Lead],
    scores: Mapping[str, float],
    batch_size: int = BATCH_SIZE,
    review_spots: int = REVIEW_SPOTS,
) -> EvaluationResult:
    """Evaluate scores using the common review policy."""
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset")

    if not model_name.strip():
        raise ValueError("Model name cannot be blank")

    if any(row.signup_30d not in (0, 1) for row in rows):
        raise ValueError("Outcome labels must be binary")

    validate_scores(rows, scores)

    results = []

    for number, batch in enumerate(
        make_batches(rows, batch_size),
        start=1,
    ):
        capacity = review_capacity(
            len(batch),
            batch_size,
            review_spots,
        )

        batch_scores = {row.mql_id: scores[row.mql_id] for row in batch}

        selected = pick_top(
            batch,
            batch_scores,
            capacity,
        )

        results.append(
            BatchResult(
                batch_number=number,
                incoming_leads=len(batch),
                review_slots=capacity,
                incoming_ids=tuple(row.mql_id for row in batch),
                incoming_labels=tuple(row.signup_30d for row in batch),
                selected_ids=tuple(row.mql_id for row in selected),
                captured_signups=sum(row.signup_30d for row in selected),
                available_signups=sum(row.signup_30d for row in batch),
            )
        )

    return EvaluationResult(
        model_name=model_name,
        batches=tuple(results),
    )


def additional_signups_per_100(
    candidate: EvaluationResult,
    baseline: EvaluationResult,
) -> float:
    """Calculate improvement over an identical evaluation population."""
    if candidate.incoming_leads != baseline.incoming_leads:
        raise ValueError("Incoming lead counts differ")

    if candidate.reviewed_leads != baseline.reviewed_leads:
        raise ValueError("Review capacities differ")

    def batch_signature(result: EvaluationResult) -> tuple:
        return tuple(
            (
                batch.batch_number,
                batch.incoming_leads,
                batch.review_slots,
                batch.incoming_ids,
                batch.incoming_labels,
                batch.available_signups,
            )
            for batch in result.batches
        )

    if batch_signature(candidate) != batch_signature(baseline):
        raise ValueError("Evaluation batches differ")

    return candidate.signups_per_100 - baseline.signups_per_100


def result_summary(result: EvaluationResult) -> dict:
    """Return aggregate metrics for reporting."""
    return {
        "model": result.model_name,
        "batches": len(result.batches),
        "incoming_leads": result.incoming_leads,
        "reviewed_leads": result.reviewed_leads,
        "available_signups": result.available_signups,
        "captured_signups": result.captured_signups,
        "precision": result.precision,
        "recall": result.recall,
        "prevalence": result.prevalence,
        "lift": result.lift,
        "signups_per_100": result.signups_per_100,
    }
