"""Tests for Sonam's PyTorch model and error analysis. Run: python -m pytest -q"""

import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from error_analysis import segment_table, worst_predictions
from olist_checkpoint import Lead
from pytorch_model import RARE, TorchLeadModel, Vocab, eligible_history, load_config, pick_top, train

CONFIG = load_config(Path(__file__).parent / "configs" / "base.yaml")
CONFIG["pytorch"]["epochs"] = 150  # keep tests fast
AS_OF = date(2018, 3, 1)


def synthetic(n: int = 600, seed: int = 1) -> list[Lead]:
    """Referral leads sign up often; others rarely. No real Olist rows are used."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        origin = rng.choice(["referral", "social", "paid_search", ""])
        contact = date(2017, 10, 1) + timedelta(days=rng.randrange(0, 150))
        rate = 0.6 if origin == "referral" else 0.05
        rows.append(Lead(f"id{i}", contact, f"page{i % 5}", origin, int(rng.random() < rate)))
    return rows


@pytest.fixture(scope="module")
def model():
    return train(synthetic(), AS_OF, CONFIG)


@pytest.mark.parametrize(
    ("contact", "expected"),
    [(date(2018, 1, 29), True), (date(2018, 1, 30), False), (date(2018, 1, 31), False)],
)
def test_eligibility_boundary(contact, expected):
    # Scoring on Mar 1: a Jan 30 lead's day 30 is Mar 1 itself, so it is not yet history.
    row = Lead("x", contact, "p", "social", 1)
    assert bool(eligible_history([row], AS_OF, 30)) is expected


def test_open_window_rows_not_used_in_training():
    rows = synthetic()
    open_row = Lead("open", AS_OF - timedelta(days=10), "brand-new-page", "email", 1)
    model = train([*rows, open_row], AS_OF, CONFIG)
    assert model.train_rows == len(eligible_history(rows, AS_OF, 30))
    assert "email" not in model.vocab.origins


def test_learns_obvious_signal(model):
    assert model.score_one("2018-03-05", "referral", "page1") > model.score_one(
        "2018-03-05", "social", "page1"
    )


@pytest.mark.parametrize(
    ("origin", "page"), [("", ""), (None, None), ("never-seen", "never-seen"), ("unknown", "x")]
)
def test_odd_inputs_still_score(model, origin, page):
    p = model.score_one("2018-03-05", origin, page)
    assert 0.0 <= p <= 1.0


@pytest.mark.parametrize("bad", ["", "2018-13-01", "yesterday"])
def test_bad_date_raises_value_error(model, bad):
    with pytest.raises(ValueError):
        model.score_one(bad, "social", "page1")


def test_rare_pages_share_bucket():
    rows = synthetic(100)
    vocab = Vocab.fit(rows, min_page_leads=1000)
    assert vocab.encode("social", "page1", AS_OF)[1] == vocab.pages.index(RARE)


def test_same_seed_same_scores():
    a = train(synthetic(), AS_OF, CONFIG).score_one("2018-03-05", "social", "page2")
    b = train(synthetic(), AS_OF, CONFIG).score_one("2018-03-05", "social", "page2")
    assert a == b


def test_save_load_round_trip_and_no_overwrite(model, tmp_path):
    folder = tmp_path / "v1"
    model.save(folder)
    loaded = TorchLeadModel.load(folder)
    assert loaded.score_one("2018-03-05", "referral", "page3") == pytest.approx(
        model.score_one("2018-03-05", "referral", "page3")
    )
    with pytest.raises(FileExistsError):
        model.save(folder)


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="No saved model"):
        TorchLeadModel.load(tmp_path / "nothing")


def test_no_history_raises():
    with pytest.raises(ValueError, match="No eligible"):
        train([], AS_OF, CONFIG)


@pytest.mark.parametrize(("n_rows", "expected"), [(100, 20), (200, 40), (50, 10)])
def test_review_budget(n_rows, expected):
    rows = synthetic(n_rows)
    scores = {r.mql_id: random.Random(r.mql_id).random() for r in rows}
    assert len(pick_top(rows, scores, 20, 100)) == expected


def test_worst_predictions_hide_ids(model):
    rows = synthetic(200, seed=7)
    worst = worst_predictions(rows, model.score_many(rows), n=10)
    assert len(worst["missed_signups"]) == 10 and len(worst["false_alarms"]) == 10
    assert all("mql_id" not in row for row in worst["false_alarms"])
    assert all(row["signup_30d"] == 1 for row in worst["missed_signups"])


def test_segment_table_adds_up(model):
    rows = synthetic(300, seed=3)
    scores = model.score_many(rows)
    picked = pick_top(rows, scores, 20, 100)
    table = segment_table(rows, picked)
    assert sum(r["leads"] for r in table) == 300
    assert sum(r["picked"] for r in table) == len(picked)
    assert any(r["origin"] == "<missing>" for r in table)
