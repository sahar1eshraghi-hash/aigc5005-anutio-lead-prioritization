"""Tests for Sonam's PyTorch error report. Synthetic rows only; no Olist data."""

from datetime import date

import pytest

from olist_checkpoint import Lead
from pytorch_error_report import bucket_table, page_history_bucket, source_rates


@pytest.mark.parametrize(
    ("count", "expected"),
    [
        (0, "unseen page"),
        (1, "rare page (1-19 earlier leads)"),
        (19, "rare page (1-19 earlier leads)"),
        (20, "common page (20+ earlier leads)"),
    ],
)
def test_page_history_bucket_edges(count, expected):
    assert page_history_bucket(count, 20) == expected


def test_bucket_table_counts_picks_and_misses():
    rows = [
        Lead("a", date(2018, 3, 1), "p", "social", 1),
        Lead("b", date(2018, 3, 1), "p", "social", 1),
        Lead("c", date(2018, 3, 1), "q", "social", 0),
    ]
    buckets = {"a": "common", "b": "rare", "c": "common"}
    table = {r["page_history"]: r for r in bucket_table(rows, {"a", "c"}, buckets)}
    assert table["common"] == {
        "page_history": "common",
        "leads": 2,
        "signups": 1,
        "picked": 2,
        "captured": 1,
        "missed": 0,
    }
    assert table["rare"]["missed"] == 1 and table["rare"]["picked"] == 0


def test_source_rates_compare_history_and_practice():
    history = [Lead(str(i), date(2018, 1, 1), "p", "social", int(i < 1)) for i in range(10)]
    scored = [Lead(f"s{i}", date(2018, 3, 1), "p", "social", int(i < 5)) for i in range(10)]
    scored.append(Lead("blank", date(2018, 3, 1), "p", "", 0))
    rates = {r["origin"]: r for r in source_rates(history, scored)}
    assert rates["social"]["history_rate"] == 0.1 and rates["social"]["practice_rate"] == 0.5
    assert rates["<missing>"]["history_rate"] is None


def test_report_holds_aggregates_only():
    from practice_splits import PracticeSplit
    from pytorch_error_report import analyse
    from pytorch_model import load_config

    config = load_config()
    config["pytorch"]["epochs"] = 20
    history = tuple(
        Lead(f"h{i}", date(2018, 1, 1 + i % 20), "p", "social" if i % 3 else "referral", int(i % 3 == 0))
        for i in range(60)
    )
    scoring = tuple(
        Lead(f"s{i}", date(2018, 3, 1 + i % 7), "p" if i % 2 else "new", "social", int(i % 4 == 0))
        for i in range(40)
    )
    report = analyse([PracticeSplit("fold", date(2018, 3, 1), date(2018, 3, 8), history, scoring)], config)
    assert "missed_signups" not in report and "false_alarms" not in report
    assert report["picked"] == 8 and report["practice_leads"] == 40
    text = str(report)
    assert all(f"s{i}'" not in text for i in range(40))
