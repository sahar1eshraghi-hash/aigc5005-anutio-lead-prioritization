"""Reproduce March reports and historical training, never May scoring."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import sklearn

from final_evaluation import prepare_final_population, verify_olist_population
from logreg_model import fit_and_save_logreg
from olist_checkpoint import load_leads
from practice_splits import FINAL_TEST_START
from run_final_evaluation import MODEL_COMMIT, SELECTION, git, verify_implementation

PUBLISHED_MAY_COMMIT = "c9704cee8abce8ab852d2b9ad49eaf57108ef09d"
PROTECTED = (
    Path("reports/final.json"),
    Path("registry/logreg-final-v1/model.pkl"),
    Path("registry/logreg-final-v1/model.metadata.json"),
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot() -> dict[str, str]:
    return {path.as_posix(): digest(path) for path in PROTECTED}


def verify_preserved(before: dict[str, str]) -> None:
    if snapshot() != before:
        raise ValueError("Original May artifacts changed")


def verify_original() -> dict[str, str]:
    before = snapshot()
    for path in PROTECTED:
        published_blob = git("rev-parse", f"{PUBLISHED_MAY_COMMIT}:{path.as_posix()}")
        # Hash as Git does so a Windows CRLF checkout matches the published JSON.
        if git("hash-object", str(path)) != published_blob:
            raise ValueError(f"File differs from the published May artifact: {path}")
    metadata = json.loads(PROTECTED[2].read_text(encoding="utf-8"))
    if before[PROTECTED[1].as_posix()] != metadata["model_sha256"]:
        raise ValueError("Original model checksum mismatch")
    return before


def write_logreg_card(folder: Path) -> None:
    """Document this version using saved metadata and the original aggregate May results."""
    meta = json.loads((folder / "model.metadata.json").read_text(encoding="utf-8"))
    result = json.loads(PROTECTED[0].read_text(encoding="utf-8"))
    model, rule = result["model"], result["baseline"]
    prep = result["preparation"]
    original_version = Path(result["model_path"]).parent.name
    provenance = f"The team evaluated `{original_version}` once on May leads."
    if meta.get("reproduction_only"):
        provenance += " This version was retrained on historical leads and has no separate May score."
    target_status = "met" if result["target_met"] else "missed"

    card = f"""# Model card for {meta["model_version"]}

## Intended use

Rank incoming Olist leads for a team with {prep["review_spots_per_full_batch"]} review spots
per {prep["batch_size"]} incoming leads.
The score estimates whether Olist will record a seller signup
within {prep["window_days"]} days of first contact.

## Model

Logistic regression in scikit-learn {meta["sklearn_version"]} (max_iter=1000, random_state=42).
It uses lead source and landing page as categories, plus contact month and weekday as numeric inputs.
Model file SHA-256: `{meta["model_sha256"]}`.

## Data

Training used {meta["training_rows"]:,} Olist leads whose full signup window ended
before {meta["cutoff_date"]}.
Training fingerprint (SHA-256): `{meta["training_fingerprint"]}`.

## Results

{provenance}
In that test, each method reviewed {model["reviewed_leads"]} of {model["incoming_leads"]:,} incoming leads.
Logistic regression captured {model["captured_signups"]} recorded signups and the landing-page rule captured
{rule["captured_signups"]}. The gain of {result["additional_signups_per_100"]:.3f} per 100 incoming leads
{target_status} the target of {prep["success_target_per_100"]}.

## Limits

A recorded Olist signup measures marketplace activity. Anutio still needs its own definition of a qualified
prospect and a test on its own leads. This comparison measures which signups the rankings captured.
It cannot establish whether contacting a lead caused a signup.
"""
    (folder / "model_card.md").write_text(card, encoding="utf-8")


def run_script(script: str, *args: str) -> None:
    subprocess.run([sys.executable, "-B", script, *args], check=True)


def reproduce(data_folder: Path) -> Path:
    verify_implementation()
    before = verify_original()
    rows, _ = load_leads(data_folder)
    population = prepare_final_population(rows)
    verify_olist_population(population)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    name = f"logreg-reproduction-{stamp}"
    output = Path("registry") / name
    output.mkdir(parents=True, exist_ok=False)
    try:
        reports = output / "reports"
        run_script("practice_reporting.py", str(data_folder), "--output", str(reports))
        run_script("pytorch_error_report.py", str(data_folder), "--reports", str(reports))
        model = output / "model.pkl"
        fit_and_save_logreg(
            list(population.training), output_path=model, cutoff_date=FINAL_TEST_START, model_version=name
        )
        meta = model.with_suffix(".metadata.json")
        metadata = json.loads(meta.read_text(encoding="utf-8"))
        if metadata["model_sha256"] != digest(model):
            raise ValueError("Reproduced model checksum mismatch")
        metadata.update(
            training_rows=len(population.training),
            training_fingerprint=population.training_fingerprint,
            sklearn_version=sklearn.__version__,
            selection_commit=SELECTION,
            implementation_commit=MODEL_COMMIT,
            reproduction_only=True,
            may_evaluated=False,
        )
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        write_logreg_card(output)
        verify_preserved(before)
        manifest = {
            "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "run_utc": datetime.now(UTC).isoformat(),
            "may_evaluated": False,
            "original_artifacts": before,
            "artifacts": {
                p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*")) if p.is_file()
            },
        }
        (output / "reproduction.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    finally:
        verify_preserved(before)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", type=Path)
    args = parser.parse_args()
    output = reproduce(args.data_folder.resolve())
    print(f"Reproduction complete: {output}. No May performance evaluation executed.")


if __name__ == "__main__":
    main()
