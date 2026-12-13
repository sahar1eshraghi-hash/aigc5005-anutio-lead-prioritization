"""Checkpoint logistic regression model and single-lead scorer for lead prioritization."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import random
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from olist_checkpoint import WINDOW_DAYS, Lead, load_leads
from practice_splits import FINAL_TEST_START, PRACTICE_PERIODS, build_practice_splits

DEFAULT_MODEL_PATH = Path("artifacts/logreg_v2_sk191.pkl")
DEFAULT_MODEL_VERSION = "logreg-v2-sk191"
DEFAULT_CUTOFF_DATE = PRACTICE_PERIODS[0][0]


@dataclass(frozen=True)
class SavedLogRegArtifact:
    model_version: str
    cutoff_date: str
    pipeline: Pipeline


def _eligible_matured_leads(leads: list[Lead], cutoff_date: date) -> list[Lead]:
    """Return leads whose full 30-day outcome window completed before cutoff_date."""
    if cutoff_date > FINAL_TEST_START:
        raise ValueError("Cutoff date cannot exceed May 1, 2018 (final test start).")
    return [lead for lead in leads if (cutoff_date - lead.first_contact_date).days > WINDOW_DAYS]


def _leads_to_dataframe(leads: list[Lead]) -> pd.DataFrame:
    rows = []
    for lead in leads:
        d = asdict(lead)
        contact_dt = (
            d["first_contact_date"]
            if isinstance(d["first_contact_date"], date)
            else date.fromisoformat(str(d["first_contact_date"]))
        )
        rows.append(
            {
                "origin": (d.get("origin") or "missing").strip() or "missing",
                "landing_page_id": (d.get("landing_page_id") or "missing").strip() or "missing",
                "contact_month": contact_dt.month,
                "contact_dayofweek": contact_dt.weekday(),
                "signup_30d": int(d["signup_30d"]),
            }
        )
    return pd.DataFrame(rows)


def _synthetic_leads(n: int = 120, seed: int = 42) -> list[Lead]:
    rng = random.Random(seed)
    origins = ["organic_search", "paid_search", "social_media", "direct_traffic"]
    pages = ["lp_001", "lp_002", "lp_003", "lp_004"]
    start = date(2018, 1, 10)
    leads: list[Lead] = []
    for idx in range(n):
        origin = rng.choice(origins)
        page = rng.choice(pages)
        dt = start + timedelta(days=rng.randint(0, 75))
        signup = int(rng.random() < (0.28 if origin in ("organic_search", "paid_search") else 0.12))
        leads.append(
            Lead(
                mql_id=f"syn-{idx:04d}",
                first_contact_date=dt,
                landing_page_id=page,
                origin=origin,
                signup_30d=signup,
            )
        )
    return leads


def _write_model_metadata(model_path: Path, model_version: str, cutoff_iso: str) -> Path:
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    meta_path = model_path.with_suffix(".metadata.json")
    payload = {
        "model_version": model_version,
        "cutoff_date": cutoff_iso,
        "model_file": model_path.name,
        "model_sha256": digest,
    }
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return meta_path


def fit_and_save_logreg(
    leads: list[Lead],
    output_path: Path = DEFAULT_MODEL_PATH,
    cutoff_date: date = DEFAULT_CUTOFF_DATE,
    model_version: str = DEFAULT_MODEL_VERSION,
) -> SavedLogRegArtifact:
    """Fit logistic regression only on matured leads before cutoff_date and save artifact."""
    eligible = _eligible_matured_leads(leads, cutoff_date)
    if not eligible:
        raise ValueError("No leads with a matured 30-day window before cutoff_date.")

    classes = {int(lead.signup_30d) for lead in eligible}
    if classes != {0, 1}:
        raise ValueError("Eligible training leads must contain both 0 and 1 outcomes.")

    df = _leads_to_dataframe(eligible)
    feature_cols = ["origin", "landing_page_id", "contact_month", "contact_dayofweek"]
    X = df[feature_cols]
    y = df["signup_30d"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cats", OneHotEncoder(handle_unknown="ignore"), ["origin", "landing_page_id"]),
            ("nums", "passthrough", ["contact_month", "contact_dayofweek"]),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    pipeline.fit(X, y)

    artifact = SavedLogRegArtifact(
        model_version=model_version,
        cutoff_date=cutoff_date.isoformat(),
        pipeline=pipeline,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("wb") as f:
        pickle.dump(artifact, f)

    _write_model_metadata(output_path, model_version, cutoff_date.isoformat())
    return artifact


class _ArtifactUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if name == "SavedLogRegArtifact" and module in ("__main__", "logreg_model"):
            return SavedLogRegArtifact
        return super().find_class(module, name)


def load_saved_logreg(model_path: Path = DEFAULT_MODEL_PATH) -> SavedLogRegArtifact:
    with model_path.open("rb") as f:
        return _ArtifactUnpickler(f).load()


def score_one_lead(
    origin: str | None,
    landing_page_id: str | None,
    first_contact_date: str | date,
    model_path: Path = DEFAULT_MODEL_PATH,
    artifact: SavedLogRegArtifact | None = None,
) -> dict[str, Any]:
    """Score a single lead using only intake fields; returns probability and model version."""
    loaded = artifact or load_saved_logreg(model_path)
    contact_dt = (
        first_contact_date
        if isinstance(first_contact_date, date)
        else date.fromisoformat(str(first_contact_date))
    )
    row = pd.DataFrame(
        [
            {
                "origin": (origin or "missing").strip() or "missing",
                "landing_page_id": (landing_page_id or "missing").strip() or "missing",
                "contact_month": contact_dt.month,
                "contact_dayofweek": contact_dt.weekday(),
            }
        ]
    )
    proba = float(loaded.pipeline.predict_proba(row)[0][1])
    return {
        "signup_30d_probability": round(proba, 6),
        "model_version": loaded.model_version,
    }


def _resolve_training_leads(
    leads: list[Lead],
    cutoff_date: date,
    practice_fold: int | None,
) -> tuple[list[Lead], date]:
    if practice_fold is not None:
        splits = build_practice_splits(leads)
        if practice_fold < 1 or practice_fold > len(splits):
            raise ValueError(f"practice_fold must be between 1 and {len(splits)}.")
        selected = splits[practice_fold - 1]
        return list(selected.training), selected.start
    return _eligible_matured_leads(leads, cutoff_date), cutoff_date


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save checkpoint logistic regression model.")
    parser.add_argument("data_folder", type=Path, help="Folder containing official Olist CSVs")
    parser.add_argument(
        "--cutoff-date",
        type=date.fromisoformat,
        default=DEFAULT_CUTOFF_DATE,
        help="Cutoff date (YYYY-MM-DD); only leads >30 days prior are used",
    )
    parser.add_argument(
        "--practice-fold",
        type=int,
        choices=[1, 2, 3, 4],
        default=None,
        help="Optional March fold (1..4) from practice_splits.py",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Output pickle path",
    )
    args = parser.parse_args()

    raw_leads, _ = load_leads(args.data_folder)
    training_leads, effective_cutoff = _resolve_training_leads(
        raw_leads, args.cutoff_date, args.practice_fold
    )
    artifact = fit_and_save_logreg(
        training_leads,
        output_path=args.out,
        cutoff_date=effective_cutoff,
        model_version=DEFAULT_MODEL_VERSION,
    )
    sample = score_one_lead(
        "social",
        "88740e65d5d6b056e0cda098e1ea6313",
        "2018-02-01",
        artifact=artifact,
    )
    print(f"Saved {artifact.model_version} -> {args.out} | sample: {sample}")


if __name__ == "__main__":
    main()
