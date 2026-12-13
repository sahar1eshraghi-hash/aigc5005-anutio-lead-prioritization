"""Execute the approved May comparison once; retain aggregate evidence only."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import sklearn

from evaluation import additional_signups_per_100, result_summary
from final_evaluation import (
    compare_final_scores,
    preparation_summary,
    prepare_final_population,
    verify_olist_population,
)
from logreg_model import fit_and_save_logreg, score_one_lead
from olist_checkpoint import landing_page_rule, load_leads
from practice_splits import FINAL_TEST_START

SELECTION = "61648a3f9e4d2c535a71670114ff50c7a51749d8"
MODEL_COMMIT = "8add24cdbef0352d69c545896e3a4f23cda8173d"
RULE_COMMIT = "dbf8045b64fbbd1a45a10aef130396603844433c"
VERSION = "logreg-final-v1"


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def verify_implementation():
    if sklearn.__version__ != "1.9.1":
        raise ValueError("Approved scikit-learn version required")
    for commit, filename in (
        (SELECTION, "MODEL_SELECTION.md"),
        (MODEL_COMMIT, "logreg_model.py"),
        (RULE_COMMIT, "olist_checkpoint.py"),
    ):
        if git("rev-parse", f"{commit}:{filename}") != git("hash-object", filename):
            raise ValueError(f"Approved file mismatch: {filename}")
    if git("status", "--porcelain"):
        raise ValueError("Commit runner and tests before execution; working tree must be clean")


def reserve(lock: Path, result: Path):
    if result.exists():
        raise FileExistsError("Final results already exist; do not rerun")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x", encoding="utf-8") as stream:
        stream.write("Final evaluation started. Do not remove or rerun without team review.\n")


def summarize(model, rule, population):
    gain = additional_signups_per_100(model, rule)
    extra = model.captured_signups - rule.captured_signups
    return {
        "model": result_summary(model),
        "baseline": result_summary(rule),
        "additional_captured_signups": extra,
        "additional_signups_per_100": gain,
        "required_additional_signups": population.required_additional_signups,
        "target_met": extra >= population.required_additional_signups,
    }


def execute(data_folder: Path, lock: Path):
    verify_implementation()
    result = Path("reports/final.json")
    model_path = Path("registry") / VERSION / "model.pkl"
    if model_path.parent.exists() or result.exists() or lock.exists():
        raise FileExistsError("Existing final artifact, result or lock; stop and consult team")
    rows, _ = load_leads(data_folder)
    population = prepare_final_population(rows)
    verify_olist_population(population)
    prep = preparation_summary(population)
    commit = git("rev-parse", "HEAD")
    reserve(lock, result)
    artifact = fit_and_save_logreg(
        list(population.training),
        output_path=model_path,
        cutoff_date=FINAL_TEST_START,
        model_version=VERSION,
    )
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    metadata_path = model_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata["model_sha256"] != digest:
        raise ValueError("Model checksum mismatch")
    metadata.update(
        training_rows=len(population.training),
        training_fingerprint=population.training_fingerprint,
        sklearn_version=sklearn.__version__,
        selection_commit=SELECTION,
        implementation_commit=MODEL_COMMIT,
    )
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    def model_scorer(history, intake):
        return {
            row.mql_id: score_one_lead(
                row.origin,
                row.landing_page_id,
                row.first_contact_date,
                artifact=artifact,
            )["signup_30d_probability"]
            for row in intake
        }

    def rule_scorer(history, intake):
        rule = landing_page_rule(list(history), FINAL_TEST_START)
        return {row.mql_id: rule.score(row.landing_page_id) for row in intake}

    model, rule = compare_final_scores(population, "logreg", model_scorer, "landing_page", rule_scorer)
    payload = summarize(model, rule, population)
    payload.update(
        preparation=prep,
        selection_commit=SELECTION,
        runner_commit=commit,
        model_commit=MODEL_COMMIT,
        rule_commit=RULE_COMMIT,
        model_sha256=digest,
        model_path=model_path.as_posix(),
        final_test_executed=True,
    )
    result.parent.mkdir(parents=True, exist_ok=True)
    with result.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", type=Path)
    parser.add_argument("--lock", type=Path, required=True)
    parser.add_argument("--execute-approved-may", action="store_true", required=True)
    args = parser.parse_args()
    execute(args.data_folder, args.lock.resolve())


if __name__ == "__main__":
    main()
