"""Export aggregate March-only results and experiment provenance."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from baselines import strongest_simple_rule
from candidate_comparison import (
    compare_candidates,
    logistic_scores,
    pytorch_scores,
    tree_scores,
    validate_config,
)
from evaluation import additional_signups_per_100, result_summary
from olist_checkpoint import load_leads
from practice_splits import build_practice_splits
from pytorch_model import load_config


def report_rows(per_fold, combined):
    baseline = strongest_simple_rule(combined)
    results, spread = [], []
    for fold, methods in [*per_fold.items(), ("pooled", combined)]:
        for name, result in methods.items():
            gain = additional_signups_per_100(result, methods[baseline])
            results.append(
                {"fold": fold, **result_summary(result), "baseline": baseline, "gain_per_100": gain}
            )
    for name, result in combined.items():
        rates = [methods[name].signups_per_100 for methods in per_fold.values()]
        gains = [
            additional_signups_per_100(methods[name], methods[baseline]) for methods in per_fold.values()
        ]
        spread.append(
            {
                "model": name,
                "folds": len(rates),
                "pooled_signups_per_100": result.signups_per_100,
                "mean_signups_per_100": statistics.mean(rates),
                "sample_sd_signups_per_100": statistics.stdev(rates) if len(rates) > 1 else 0.0,
                "min_signups_per_100": min(rates),
                "max_signups_per_100": max(rates),
                "mean_gain_per_100": statistics.mean(gains),
                "sample_sd_gain_per_100": statistics.stdev(gains) if len(gains) > 1 else 0.0,
            }
        )
    return results, spread


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def settings(name, config, index):
    shared = {k: config[k] for k in ("window_days", "batch_size", "review_spots")}
    shared.update(partial_batch="floor", tie_break="ascending lead ID")
    specific = {
        "random": {"seed": config["seed"] + index},
        "source": {"min_group_leads": 20, "fallback": "overall rate"},
        "landing_page": {"min_group_leads": 20, "fallback": "overall rate"},
        "logreg": {"max_iter": 1000, "random_state": 42, "score_decimals": 6},
        "tree_d3": {"max_depth": 3, "random_state": 42},
        "pytorch": {"seed": config["seed"], **config["pytorch"]},
    }
    return json.dumps({**shared, **specific[name]}, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    config = load_config(args.config)
    validate_config(config)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_hashes = {
        name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
        for name in (
            "candidate_comparison.py",
            "evaluation.py",
            "baselines.py",
            "practice_splits.py",
            "olist_checkpoint.py",
            "logreg_model.py",
            "pytorch_model.py",
            "practice_reporting.py",
        )
    }
    versions = {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "torch", "PyYAML")}
    rows, _ = load_leads(args.data_folder)
    splits = build_practice_splits(rows)
    per_fold, combined = compare_candidates(
        splits,
        {
            "logreg": logistic_scores,
            "tree_d3": tree_scores,
            "pytorch": lambda split: pytorch_scores(split, config),
        },
    )
    results, spread = report_rows(per_fold, combined)
    stamp = datetime.now(UTC).isoformat()
    log = []
    for index, split in enumerate(splits):
        for row in results:
            if row["fold"] == split.name:
                log.append(
                    {
                        "run_utc": stamp,
                        "commit": commit,
                        "training_start": min(r.first_contact_date for r in split.training),
                        "cutoff": split.start,
                        "scoring_end_exclusive": split.end,
                        "training_rows": len(split.training),
                        "training_signups": sum(r.signup_30d for r in split.training),
                        "training_fingerprint": split.training_fingerprint,
                        "settings": settings(row["model"], config, index),
                        "python": platform.python_version(),
                        "dependencies": json.dumps(versions, sort_keys=True),
                        "source_sha256": json.dumps(source_hashes, sort_keys=True),
                        **row,
                    }
                )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in [("results.csv", results), ("fold_summary.csv", spread), ("run_log.csv", log)]:
        write_csv(args.output / name, data)
        print(f"{name}: {len(data)} rows")
    print("March reporting complete. No May performance evaluation executed.")


if __name__ == "__main__":
    main()
