"""Checkpoint logistic regression model and single-lead scorer for lead prioritization."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path
import pickle
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from olist_checkpoint import Lead, load_leads

DEFAULT_MODEL_PATH = Path("artifacts/logreg_checkpoint_v1.pkl")
DEFAULT_CUTOFF_DATE = date(2018, 4, 1)


@dataclass(frozen=True)
class SavedLogRegArtifact:
    model_version: str
    cutoff_date: str
    pipeline: Pipeline


def _synthetic_leads(n: int = 400) -> list[Lead]:
    """Generate realistic pre-May 2018 sample leads when Olist CSVs aren't local yet."""
    origins = ["paid_search", "organic_search", "social", "direct_traffic", "unknown"]
    pages = [
        "22c2986972959182f93e47d6542419f4",
        "58326be26213929def2b4233045f125e",
        "8874965abc1029384756102938475610",
        "missing_landing_page",
    ]
    start = date(2017, 10, 1)
    leads: list[Lead] = []
    for i in range(n):
        contact_dt = start + timedelta(days=i % 175)  # Stays before late March 2018
        orig = origins[i % len(origins)]
        page = pages[(i * 3) % len(pages)]
        signup = 1 if (orig in {"paid_search", "organic_search"} and i % 4 == 0) else int(i % 14 == 0)
        leads.append(
            Lead(
                mql_id=f"synth_{i:04d}",
                first_contact_date=contact_dt,
                landing_page_id=page,
                origin=orig,
                signup_30d=signup,
            )
        )
    return leads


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


def fit_and_save_logreg(
    leads: list[Lead],
    output_path: Path = DEFAULT_MODEL_PATH,
    cutoff_date: date = DEFAULT_CUTOFF_DATE,
    model_version: str = "logreg-v1-checkpoint",
) -> SavedLogRegArtifact:
    """Fit logistic regression only on leads before cutoff_date and save artifact."""
    eligible = [lead for lead in leads if lead.first_contact_date <= cutoff_date]
    if not eligible:
        raise ValueError("No eligible leads found on or before cutoff_date.")

    df = _leads_to_dataframe(eligible)
    X = df[["origin", "landing_page_id", "contact_month", "contact_dayofweek"]]
    y = df["signup_30d"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cats",
                OneHotEncoder(handle_unknown="ignore"),
                ["origin", "landing_page_id"],
            ),
            (
                "nums",
                "passthrough",
                ["contact_month", "contact_dayofweek"],
            ),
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

    return artifact


def load_saved_logreg(model_path: Path = DEFAULT_MODEL_PATH) -> SavedLogRegArtifact:
    with model_path.open("rb") as f:
        return pickle.load(f)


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and save checkpoint logistic regression model.")
    parser.add_argument("data_folder", type=Path, nargs="?", help="Folder containing Olist CSVs")
    parser.add_argument("--synthetic", action="store_true", help="Use synthetic leads if CSVs aren't local")
    parser.add_argument("--out", type=Path, default=DEFAULT_MODEL_PATH, help="Output pickle path")
    args = parser.parse_args()

    if args.synthetic or args.data_folder is None:
        leads = _synthetic_leads()
        version = "logreg-v1-checkpoint-synthetic"
    else:
        leads, _ = load_leads(args.data_folder)
        version = "logreg-v1-checkpoint"

    artifact = fit_and_save_logreg(leads, output_path=args.out, model_version=version)
    sample = score_one_lead("paid_search", "22c2986972959182f93e47d6542419f4", "2018-02-15", artifact=artifact)
    print(f"Saved {artifact.model_version} to {args.out} | sample score: {sample}")


if __name__ == "__main__":
    main()
