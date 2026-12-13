"""Reproducible baseline comparisons on chronological practice folds."""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

from evaluation import (
    RANDOM_SEED,
    EvaluationResult,
    additional_signups_per_100,
    evaluate_scores,
    result_summary,
)
from olist_checkpoint import (
    WINDOW_DAYS,
    Lead,
    landing_page_rule,
    load_leads,
    source_rule,
)
from practice_splits import (
    FINAL_TEST_START,
    PracticeSplit,
    build_practice_splits,
)

BASELINE_NAMES = ("random", "source", "landing_page")
SIMPLE_RULE_NAMES = ("source", "landing_page")


def random_scores(
    rows: Sequence[Lead],
    seed: int = RANDOM_SEED,
) -> dict[str, float]:
    """Generate deterministic random scores without using outcomes."""
    ordered = sorted(
        rows,
        key=lambda row: (row.first_contact_date, row.mql_id),
    )

    if len({row.mql_id for row in ordered}) != len(ordered):
        raise ValueError("Duplicate lead IDs")

    rng = random.Random(seed)

    return {row.mql_id: rng.random() for row in ordered}


def baseline_scores(
    split: PracticeSplit,
    seed: int = RANDOM_SEED,
) -> dict[str, dict[str, float]]:
    """Fit historical rules using eligible training rows only."""
    if split.start >= split.end:
        raise ValueError("Invalid practice period")

    if split.end > FINAL_TEST_START:
        raise ValueError("Practice period overlaps final test")

    latest = split.end - timedelta(days=1)
    if (FINAL_TEST_START - latest).days <= WINDOW_DAYS:
        raise ValueError("Practice outcomes do not mature before final test")

    if any((split.start - row.first_contact_date).days <= WINDOW_DAYS for row in split.training):
        raise ValueError("Immature training outcomes")

    if any(not split.start <= row.first_contact_date < split.end for row in split.scoring):
        raise ValueError("Scoring row outside practice period")

    training_ids = {row.mql_id for row in split.training}
    scoring_ids = {row.mql_id for row in split.scoring}

    if training_ids & scoring_ids:
        raise ValueError("Training and scoring rows overlap")

    source = source_rule(
        list(split.training),
        split.start,
    )

    page = landing_page_rule(
        list(split.training),
        split.start,
    )

    return {
        "random": random_scores(split.scoring, seed),
        "source": {row.mql_id: source.score(row.origin) for row in split.scoring},
        "landing_page": {row.mql_id: page.score(row.landing_page_id) for row in split.scoring},
    }


def evaluate_baselines(
    split: PracticeSplit,
    seed: int = RANDOM_SEED,
) -> dict[str, EvaluationResult]:
    """Evaluate all baselines with the common review policy."""
    scores = baseline_scores(split, seed)

    return {
        name: evaluate_scores(
            name,
            split.scoring,
            scores[name],
        )
        for name in BASELINE_NAMES
    }


def combine_results(
    name: str,
    results: Sequence[EvaluationResult],
) -> EvaluationResult:
    """Combine fold results using pooled counts."""
    if not results:
        raise ValueError("No fold results to combine")

    if any(result.model_name != name for result in results):
        raise ValueError("Model names differ")

    batches = tuple(batch for result in results for batch in result.batches)

    ids = [lead_id for batch in batches for lead_id in batch.incoming_ids]

    if len(ids) != len(set(ids)):
        raise ValueError("Practice scoring populations overlap")

    return EvaluationResult(
        model_name=name,
        batches=batches,
    )


def run_practice_baselines(
    splits: Sequence[PracticeSplit],
    seed: int = RANDOM_SEED,
) -> tuple[
    dict[str, dict[str, EvaluationResult]],
    dict[str, EvaluationResult],
]:
    """Evaluate and aggregate all chronological practice folds."""
    if not splits:
        raise ValueError("No practice splits supplied")

    ordered = sorted(
        splits,
        key=lambda split: split.start,
    )

    if len({split.name for split in ordered}) != len(ordered):
        raise ValueError("Duplicate practice fold names")

    for previous, current in zip(ordered[:-1], ordered[1:], strict=True):
        if previous.end > current.start:
            raise ValueError("Overlapping practice periods")

    per_fold = {
        split.name: evaluate_baselines(
            split,
            seed + index,
        )
        for index, split in enumerate(ordered)
    }

    combined = {
        name: combine_results(
            name,
            [results[name] for results in per_fold.values()],
        )
        for name in BASELINE_NAMES
    }

    for name in BASELINE_NAMES:
        additional_signups_per_100(
            combined[name],
            combined["random"],
        )

    return per_fold, combined


def strongest_simple_rule(
    results: dict[str, EvaluationResult],
) -> str:
    """Choose the better simple rule using practice performance."""
    source = results["source"]
    page = results["landing_page"]

    difference = additional_signups_per_100(
        page,
        source,
    )

    # Prefer source when both rules capture the same number.
    return "landing_page" if difference > 0 else "source"


def print_results(
    results: dict[str, EvaluationResult],
) -> None:
    """Print aggregate metrics without exposing lead identifiers."""
    print(
        f"{'Model':<15}"
        f"{'Leads':>8}"
        f"{'Reviews':>9}"
        f"{'Captured':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
        f"{'Lift':>9}"
        f"{'Per 100':>10}"
    )

    print("-" * 83)

    for name, result in results.items():
        summary = result_summary(result)

        print(
            f"{name:<15}"
            f"{summary['incoming_leads']:>8}"
            f"{summary['reviewed_leads']:>9}"
            f"{summary['captured_signups']:>10}"
            f"{summary['precision']:>12.4f}"
            f"{summary['recall']:>10.4f}"
            f"{summary['lift']:>9.4f}"
            f"{summary['signups_per_100']:>10.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "data_folder",
        type=Path,
        help="Folder containing both official Olist CSV files",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
    )

    args = parser.parse_args()

    rows, _ = load_leads(args.data_folder)

    splits = build_practice_splits(rows)

    per_fold, combined = run_practice_baselines(
        splits,
        args.seed,
    )

    print("=" * 83)
    print("OLIST CHRONOLOGICAL PRACTICE BASELINE COMPARISON")
    print("=" * 83)

    for name, results in per_fold.items():
        print(f"\nPRACTICE FOLD: {name}")
        print_results(results)

    print("\nAGGREGATED MARCH PRACTICE RESULTS")
    print_results(combined)

    strongest = strongest_simple_rule(combined)

    print(f"\nStrongest simple rule: {strongest}")

    print(
        "Available recorded signups:",
        combined[strongest].available_signups,
    )

    print("\nIMPROVEMENT RELATIVE TO RANDOM")

    for name in SIMPLE_RULE_NAMES:
        gain = additional_signups_per_100(
            combined[name],
            combined["random"],
        )

        print(f"{name}: {gain:+.4f} additional signups per 100")

    print("\nMODEL SUCCESS TARGET")
    print("At least 2 additional recorded signups per 100 relative to the strongest simple rule.")

    print("\nMay final-test performance has not been evaluated.")


if __name__ == "__main__":
    main()
