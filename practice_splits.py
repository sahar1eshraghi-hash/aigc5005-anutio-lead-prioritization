"""Reproducible chronological practice splits for lead prioritization."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from olist_checkpoint import WINDOW_DAYS, Lead, load_leads

FINAL_TEST_START = date(2018, 5, 1)
FINAL_TEST_END = date(2018, 6, 1)

PRACTICE_PERIODS = (
    (date(2018, 3, 1), date(2018, 3, 8)),
    (date(2018, 3, 8), date(2018, 3, 15)),
    (date(2018, 3, 15), date(2018, 3, 22)),
    (date(2018, 3, 22), date(2018, 4, 1)),
)


@dataclass(frozen=True)
class PracticeSplit:
    """Training and scoring rows for one chronological practice period."""

    name: str
    start: date
    end: date
    training: tuple[Lead, ...]
    scoring: tuple[Lead, ...]

    @property
    def training_fingerprint(self) -> str:
        return fingerprint(self.training)


def ordered_rows(rows: list[Lead] | tuple[Lead, ...]) -> tuple[Lead, ...]:
    """Return rows in deterministic chronological order."""
    return tuple(sorted(rows, key=lambda row: (row.first_contact_date, row.mql_id)))


def fingerprint(rows: list[Lead] | tuple[Lead, ...]) -> str:
    """Hash canonical labelled rows, independently of input order."""
    records = []

    for row in ordered_rows(rows):
        record = asdict(row)
        record["first_contact_date"] = row.first_contact_date.isoformat()
        records.append(record)

    payload = json.dumps(
        records,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_unique_ids(rows: list[Lead]) -> None:
    """Reject blank or duplicate lead identifiers."""
    ids = [row.mql_id for row in rows]

    if any(not lead_id.strip() for lead_id in ids):
        raise ValueError("Blank lead ID found")

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate lead IDs found")


def build_practice_split(
    rows: list[Lead],
    start: date,
    end: date,
    name: str = "practice",
) -> PracticeSplit:
    """Build a leakage-safe split without accessing May outcomes."""
    if start >= end:
        raise ValueError("Practice start must precede its end")

    if end > FINAL_TEST_START:
        raise ValueError("Practice period overlaps the final test")

    # Every scoring outcome must have matured before model selection.
    latest_scoring_date = date.fromordinal(end.toordinal() - 1)

    if (FINAL_TEST_START - latest_scoring_date).days <= WINDOW_DAYS:
        raise ValueError("Practice outcomes may not mature before May 1")

    validate_unique_ids(rows)

    history = [row for row in rows if (start - row.first_contact_date).days > WINDOW_DAYS]

    scoring = [row for row in rows if start <= row.first_contact_date < end]

    if not history:
        raise ValueError("No eligible training rows")

    if not scoring:
        raise ValueError("No scoring rows")

    if {row.signup_30d for row in history} != {0, 1}:
        raise ValueError("Training rows must contain both outcome classes")

    training_ids = {row.mql_id for row in history}
    scoring_ids = {row.mql_id for row in scoring}

    if training_ids & scoring_ids:
        raise ValueError("Training and scoring rows overlap")

    return PracticeSplit(
        name=name,
        start=start,
        end=end,
        training=ordered_rows(history),
        scoring=ordered_rows(scoring),
    )


def build_practice_splits(rows: list[Lead]) -> list[PracticeSplit]:
    """Create the four shared March practice folds."""
    return [
        build_practice_split(
            rows,
            start,
            end,
            name=f"march_fold_{index}",
        )
        for index, (start, end) in enumerate(PRACTICE_PERIODS, start=1)
    ]


def split_summary(split: PracticeSplit) -> dict:
    """Return reproducibility metadata without individual labels."""
    return {
        "name": split.name,
        "start": split.start.isoformat(),
        "end_exclusive": split.end.isoformat(),
        "training_rows": len(split.training),
        "training_signups": sum(row.signup_30d for row in split.training),
        "scoring_rows": len(split.scoring),
        "scoring_signups": sum(row.signup_30d for row in split.scoring),
        "training_fingerprint": split.training_fingerprint,
    }


def build_manifest(splits: list[PracticeSplit]) -> dict:
    """Return shared row membership and reproducibility information."""
    return {
        "schema_version": 1,
        "window_days": WINDOW_DAYS,
        "final_test_start": FINAL_TEST_START.isoformat(),
        "final_test_end_exclusive": FINAL_TEST_END.isoformat(),
        "ordering": ["first_contact_date", "mql_id"],
        "folds": [
            {
                **split_summary(split),
                "training_ids": [row.mql_id for row in split.training],
                "scoring_ids": [row.mql_id for row in split.scoring],
            }
            for split in splits
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", type=Path)
    parser.add_argument(
        "--manifest",
        type=Path,
        help="Optional new manifest path outside the Git repository",
    )
    args = parser.parse_args()

    if args.manifest:
        repo_root = Path(__file__).resolve().parent
        if args.manifest.resolve().is_relative_to(repo_root):
            parser.error("Save the row manifest outside the repository")

    rows, _ = load_leads(args.data_folder)
    splits = build_practice_splits(rows)

    print("=" * 72)
    print("SHARED CHRONOLOGICAL PRACTICE SPLITS")
    print("=" * 72)

    for split in splits:
        summary = split_summary(split)

        print(f"\n{split.name}: {split.start} to {split.end} (exclusive)")
        print(f"Training rows: {summary['training_rows']}")
        print(f"Training signups: {summary['training_signups']}")
        print(f"Scoring rows: {summary['scoring_rows']}")
        print(f"Scoring signups: {summary['scoring_signups']}")
        print(f"Training SHA-256: {split.training_fingerprint}")

    print(f"\nTotal practice rows: {sum(len(s.scoring) for s in splits)}")

    final_count = sum(FINAL_TEST_START <= row.first_contact_date < FINAL_TEST_END for row in rows)

    print(f"Reserved May rows: {final_count}")
    print("May performance has not been evaluated.")

    if args.manifest:
        args.manifest.parent.mkdir(parents=True, exist_ok=True)

        with args.manifest.open("x", encoding="utf-8") as stream:
            json.dump(build_manifest(splits), stream, indent=2)
            stream.write("\n")

        print(f"Shared split manifest saved to: {args.manifest}")


if __name__ == "__main__":
    main()
