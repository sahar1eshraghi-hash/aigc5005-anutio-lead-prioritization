"""PyTorch error analysis on Vedant's shared March practice folds (Sonam). Never touches May.

Uses the shared folds (practice_splits), the shared review policy (evaluation.evaluate_scores)
and the same PyTorch scorer as the candidate comparison, so the picks are exactly the ones
reported there. Errors are judged against those picks:
  missed signup = a lead that signed up within 30 days but was not picked
  false alarm   = a picked lead with no recorded signup within 30 days
Writes aggregate tables only to reports/: no lead IDs and no individual lead examples.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from candidate_comparison import pytorch_scores
from error_analysis import segment_table, write_csv
from evaluation import evaluate_scores
from olist_checkpoint import Lead, load_leads
from practice_splits import PracticeSplit, build_practice_splits
from pytorch_model import load_config


def page_history_bucket(count: int, min_page_leads: int) -> str:
    """How much eligible history the lead's landing page had when the fold was scored."""
    if count == 0:
        return "unseen page"
    if count < min_page_leads:
        return f"rare page (1-{min_page_leads - 1} earlier leads)"
    return f"common page ({min_page_leads}+ earlier leads)"


def bucket_table(rows: list[Lead], picked: set[str], buckets: dict[str, str]) -> list[dict]:
    table: dict[str, dict] = {}
    for r in rows:
        s = table.setdefault(buckets[r.mql_id], {"leads": 0, "signups": 0, "picked": 0, "captured": 0})
        s["leads"] += 1
        s["signups"] += r.signup_30d
        s["picked"] += r.mql_id in picked
        s["captured"] += r.signup_30d and r.mql_id in picked
    return [
        {"page_history": k, **v, "missed": v["signups"] - v["captured"]} for k, v in sorted(table.items())
    ]


def source_rates(history: list[Lead], scored: list[Lead]) -> list[dict]:
    """Signup rate per source in the training history versus the practice leads."""
    out = []
    for origin in sorted({(r.origin or "").strip() or "<missing>" for r in scored}):
        h = [r for r in history if ((r.origin or "").strip() or "<missing>") == origin]
        s = [r for r in scored if ((r.origin or "").strip() or "<missing>") == origin]
        out.append(
            {
                "origin": origin,
                "history_leads": len(h),
                "history_rate": round(sum(r.signup_30d for r in h) / len(h), 4) if h else None,
                "practice_leads": len(s),
                "practice_rate": round(sum(r.signup_30d for r in s) / len(s), 4),
            }
        )
    return out


def analyse(splits: list[PracticeSplit], config: dict) -> dict:
    min_page = config["pytorch"]["min_page_leads"]
    rows: list[Lead] = []
    picked: set[str] = set()
    buckets: dict[str, str] = {}
    for split in splits:
        fold_scores = pytorch_scores(split, config)
        result = evaluate_scores("pytorch", split.scoring, fold_scores)
        for batch in result.batches:
            picked.update(batch.selected_ids)
        page_counts = Counter(r.landing_page_id for r in split.training)
        for r in split.scoring:
            buckets[r.mql_id] = page_history_bucket(page_counts[r.landing_page_id], min_page)
        rows.extend(split.scoring)

    last_history = list(splits[-1].training)
    history_rate = sum(r.signup_30d for r in last_history) / len(last_history)
    practice_rate = sum(r.signup_30d for r in rows) / len(rows)
    return {
        "folds": [s.name for s in splits],
        "practice_leads": len(rows),
        "picked": len(picked),
        "captured": sum(r.signup_30d for r in rows if r.mql_id in picked),
        "available_signups": sum(r.signup_30d for r in rows),
        "history_signup_rate": round(history_rate, 4),
        "practice_signup_rate": round(practice_rate, 4),
        "by_page_history": bucket_table(rows, picked, buckets),
        "by_origin": segment_table(rows, picked, "origin"),
        "source_rates": source_rates(last_history, rows),
        # Aggregates only: individual lead examples (dates, page prefixes, scores) stay out of the
        # committed report under the data card's "report aggregate results" rule.
        "missed_signups_total": sum(r.signup_30d for r in rows if r.mql_id not in picked),
        "false_alarms_total": sum(1 for r in rows if r.mql_id in picked and not r.signup_30d),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("data_folder", type=Path)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args()

    config = load_config()
    leads, _ = load_leads(args.data_folder)
    report = analyse(build_practice_splits(leads), config)

    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "pytorch_practice_errors.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(report["by_page_history"], args.reports / "pytorch_errors_by_page_history.csv")
    write_csv(report["by_origin"], args.reports / "pytorch_errors_by_origin.csv")

    print(
        f"PyTorch on {report['practice_leads']} March practice leads: picked {report['picked']}, "
        f"captured {report['captured']} of {report['available_signups']} signups"
    )
    print(
        f"Signup rate: {report['history_signup_rate']:.1%} in training history, "
        f"{report['practice_signup_rate']:.1%} in March"
    )
    print("\nBy landing-page history:")
    for row in report["by_page_history"]:
        print(f"  {row['page_history']}: {row}")
    print("\nBy source (most missed first):")
    for row in report["by_origin"][:5]:
        print(f"  {row}")
    print(f"\nTables written to {args.reports}/")


if __name__ == "__main__":
    main()
