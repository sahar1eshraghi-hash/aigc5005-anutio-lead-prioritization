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
from run_final_evaluation import MODEL_COMMIT, SELECTION, verify_implementation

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
    result = json.loads(PROTECTED[0].read_text(encoding="utf-8"))
    metadata = json.loads(PROTECTED[2].read_text(encoding="utf-8"))
    expected = "4c391ce7666bb2dc83219e5e3fbc5b27a81471baba30077bb1eda47523cb8487"
    if not result["final_test_executed"] or result["selection_commit"] != SELECTION:
        raise ValueError("Unexpected final evaluation record")
    if any(
        value != expected
        for value in (digest(PROTECTED[1]), result["model_sha256"], metadata["model_sha256"])
    ):
        raise ValueError("Original model checksum mismatch")
    return before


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
