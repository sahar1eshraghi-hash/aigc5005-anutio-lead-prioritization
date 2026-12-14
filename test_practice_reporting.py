"""Synthetic checks for aggregate reporting."""

from datetime import date

import pytest

from baselines import combine_results
from evaluation import evaluate_scores
from olist_checkpoint import Lead
from practice_reporting import report_rows, write_csv


def test_report_rows(tmp_path):
    folds = {}
    for i in range(2):
        rows = [Lead(f"{i}-{j}", date(2018, 3, i + 1), "page", "source", int(j == 0)) for j in range(5)]
        folds[str(i)] = {
            name: evaluate_scores(name, rows, {r.mql_id: float(j == pick) for j, r in enumerate(rows)})
            for name, pick in [("source", 1), ("landing_page", 0), ("logreg", i)]
        }
    pooled = {name: combine_results(name, [f[name] for f in folds.values()]) for name in folds["0"]}
    results, spread = report_rows(folds, pooled)
    assert len(results) == 9
    assert len(spread) == 3
    model = next(r for r in spread if r["model"] == "logreg")
    assert model["pooled_signups_per_100"] == 10
    assert model["mean_signups_per_100"] == 10
    assert model["sample_sd_signups_per_100"] == pytest.approx(14.1421356237)
    assert model["mean_gain_per_100"] == -10
    path = tmp_path / "results.csv"
    write_csv(path, results)
    assert len(path.read_text().splitlines()) == 10
    assert "selected_ids" not in path.read_text()
