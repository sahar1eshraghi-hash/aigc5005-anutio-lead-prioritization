"""Compare candidate models on the shared chronological practice folds."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from baselines import (
    BASELINE_NAMES,
    combine_results,
    print_results,
    run_practice_baselines,
    strongest_simple_rule,
)
from evaluation import (
    BATCH_SIZE,
    RANDOM_SEED,
    REVIEW_SPOTS,
    EvaluationResult,
    additional_signups_per_100,
    evaluate_scores,
)
from logreg_model import fit_and_save_logreg, score_one_lead
from olist_checkpoint import WINDOW_DAYS, load_leads
from practice_splits import (
    FINAL_TEST_START,
    PracticeSplit,
    build_practice_splits,
)
from pytorch_model import load_config, train

SUCCESS_TARGET = 2.0

CandidateScorer = Callable[
    [PracticeSplit],
    Mapping[str, float],
]


def validate_config(config: dict) -> None:
    """Require the same settings used by the shared evaluator."""
    expected = {
        "seed": RANDOM_SEED,
        "window_days": WINDOW_DAYS,
        "batch_size": BATCH_SIZE,
        "review_spots": REVIEW_SPOTS,
        "final_test_start": FINAL_TEST_START.isoformat(),
    }

    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Incompatible configuration: {key}")


def validate_practice_fold(split: PracticeSplit) -> None:
    """Protect the chronological and final-test boundaries."""
    if split.start >= split.end:
        raise ValueError("Invalid practice period")

    if split.end > FINAL_TEST_START:
        raise ValueError("Practice overlaps final test")

    latest = split.end - timedelta(days=1)

    if (FINAL_TEST_START - latest).days <= WINDOW_DAYS:
        raise ValueError("Practice outcomes do not mature before final test")

    if not split.training or not split.scoring:
        raise ValueError("Empty practice population")

    if any((split.start - row.first_contact_date).days <= WINDOW_DAYS for row in split.training):
        raise ValueError("Immature training outcomes")

    if any(not split.start <= row.first_contact_date < split.end for row in split.scoring):
        raise ValueError("Scoring row outside practice period")

    training_ids = {row.mql_id for row in split.training}
    scoring_ids = {row.mql_id for row in split.scoring}

    if len(training_ids) != len(split.training):
        raise ValueError("Duplicate training IDs")

    if len(scoring_ids) != len(split.scoring):
        raise ValueError("Duplicate scoring IDs")

    if training_ids & scoring_ids:
        raise ValueError("Training and scoring populations overlap")

    if {row.signup_30d for row in split.training} != {0, 1}:
        raise ValueError("Training requires both outcome classes")


def pytorch_scores(
    split: PracticeSplit,
    config: dict,
) -> dict[str, float]:
    """Train Sonam's model on one eligible historical fold."""
    validate_config(config)
    validate_practice_fold(split)

    model = train(
        list(split.training),
        split.start,
        config,
    )

    if model.train_rows != len(split.training):
        raise ValueError("PyTorch training population differs")

    if model.trained_as_of != split.start.isoformat():
        raise ValueError("PyTorch training date differs")

    # Scoring requires intake features only.
    scoring = [replace(row, signup_30d=0) for row in split.scoring]

    return model.score_many(scoring)


FEATURE_COLUMNS = ["origin", "landing_page_id", "contact_month", "contact_dayofweek"]


def logistic_scores(split: PracticeSplit) -> dict[str, float]:
    """Reuse Joe's production model with a fresh, fold-specific artifact."""
    validate_practice_fold(split)
    with TemporaryDirectory() as folder:
        artifact = fit_and_save_logreg(
            list(split.training),
            output_path=Path(folder) / "logreg.pkl",
            cutoff_date=split.start,
        )
        if artifact.cutoff_date != split.start.isoformat():
            raise ValueError("Logistic regression training date differs")
        return {
            row.mql_id: float(
                score_one_lead(
                    row.origin,
                    row.landing_page_id,
                    row.first_contact_date,
                    artifact=artifact,
                )["signup_30d_probability"]
            )
            for row in split.scoring
        }


def intake_features(rows) -> pd.DataFrame:
    """Construct the exact tree features without reading outcome labels."""
    return pd.DataFrame(
        [
            {
                "origin": (row.origin or "missing").strip() or "missing",
                "landing_page_id": (row.landing_page_id or "missing").strip() or "missing",
                "contact_month": row.first_contact_date.month,
                "contact_dayofweek": row.first_contact_date.weekday(),
            }
            for row in rows
        ],
        columns=FEATURE_COLUMNS,
    )


def tree_scores(split: PracticeSplit) -> dict[str, float]:
    """Reproduce Joe's depth-three tree with fresh training per fold."""
    validate_practice_fold(split)
    prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLUMNS)])
    model = Pipeline([("prep", prep), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))])
    model.fit(intake_features(split.training), [row.signup_30d for row in split.training])
    probabilities = model.predict_proba(intake_features(split.scoring))[:, 1]
    return {row.mql_id: float(p) for row, p in zip(split.scoring, probabilities, strict=True)}


def evaluate_candidate(
    name: str,
    split: PracticeSplit,
    scorer: CandidateScorer,
) -> EvaluationResult:
    """Score a candidate without exposing scoring outcomes."""
    validate_practice_fold(split)

    if not name.strip() or name in BASELINE_NAMES:
        raise ValueError("Invalid candidate name")

    masked_split = replace(
        split,
        scoring=tuple(replace(row, signup_30d=0) for row in split.scoring),
    )

    scores = scorer(masked_split)

    return evaluate_scores(
        name,
        split.scoring,
        scores,
    )


def compare_candidates(
    splits: Sequence[PracticeSplit],
    candidates: Mapping[str, CandidateScorer],
) -> tuple[
    dict[str, dict[str, EvaluationResult]],
    dict[str, EvaluationResult],
]:
    """Compare candidates and baselines on identical folds."""
    if not candidates:
        raise ValueError("No candidate models supplied")

    if not splits:
        raise ValueError("No practice folds supplied")

    ordered = sorted(
        splits,
        key=lambda split: split.start,
    )

    for split in ordered:
        validate_practice_fold(split)

    for name in candidates:
        if not name.strip() or name in BASELINE_NAMES:
            raise ValueError("Invalid candidate name")

    per_fold, combined = run_practice_baselines(ordered)

    for name, scorer in candidates.items():
        results = []

        for split in ordered:
            result = evaluate_candidate(
                name,
                split,
                scorer,
            )

            reference = per_fold[split.name]["random"]

            additional_signups_per_100(
                result,
                reference,
            )

            per_fold[split.name][name] = result
            results.append(result)

        combined[name] = combine_results(
            name,
            results,
        )

        additional_signups_per_100(
            combined[name],
            combined["random"],
        )

    return per_fold, combined


def comparison_summary(
    results: Mapping[str, EvaluationResult],
) -> list[dict]:
    """Return candidate gains relative to the strongest rule."""
    baseline_name = strongest_simple_rule(dict(results))
    baseline = results[baseline_name]

    summaries = []

    for name, result in results.items():
        gain = additional_signups_per_100(
            result,
            baseline,
        )

        # Compare integer counts to avoid floating-point
        # ambiguity at the exact success threshold.
        meets_target = (
            100 * (result.captured_signups - baseline.captured_signups)
            >= SUCCESS_TARGET * result.incoming_leads
        )

        summaries.append(
            {
                "model": name,
                "baseline": baseline_name,
                "captured_signups": result.captured_signups,
                "signups_per_100": result.signups_per_100,
                "gain_per_100": gain,
                "meets_practice_target": meets_target,
            }
        )

    return summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "data_folder",
        type=Path,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
    )

    args = parser.parse_args()

    config = load_config(args.config)
    validate_config(config)

    rows, _ = load_leads(args.data_folder)
    splits = build_practice_splits(rows)

    candidates = {
        "logreg": logistic_scores,
        "tree_d3": tree_scores,
        "pytorch": lambda split: pytorch_scores(
            split,
            config,
        ),
    }

    print("=" * 83)
    print("SHARED MARCH PRACTICE CANDIDATE COMPARISON")
    print("=" * 83)

    for split in splits:
        print(f"{split.name}: {len(split.training)} training, {len(split.scoring)} scoring")
        print(f"Training SHA-256: {split.training_fingerprint}")

    print("\nTraining candidate models...", flush=True)

    per_fold, combined = compare_candidates(
        splits,
        candidates,
    )

    for name, results in per_fold.items():
        print(f"\nPRACTICE FOLD: {name}")
        print_results(results)

    print("\nAGGREGATED MARCH PRACTICE RESULTS")
    print_results(combined)

    print("\nGAIN RELATIVE TO STRONGEST SIMPLE RULE")

    for summary in comparison_summary(combined):
        status = "YES" if summary["meets_practice_target"] else "NO"

        print(f"{summary['model']:<15} gain={summary['gain_per_100']:+.4f} target_met={status}")

    print("\nNo final model has been selected.")
    print("May final-test performance has not been evaluated.")


if __name__ == "__main__":
    main()
