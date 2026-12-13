"""Tests for Sonam's PyTorch model and error analysis. Run: python -m pytest -q"""

import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from error_analysis import segment_table, worst_predictions
from olist_checkpoint import Lead
from pytorch_model import (
    RARE,
    TorchLeadModel,
    Vocab,
    check_practice_period,
    eligible_history,
    load_config,
    pick_top,
    train,
    train_final_model,
    write_model_card,
)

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


@pytest.mark.parametrize(("n_rows", "expected"), [(100, 20), (200, 40), (50, 10), (98, 19)])
def test_review_budget(n_rows, expected):
    rows = synthetic(n_rows)
    scores = {r.mql_id: random.Random(r.mql_id).random() for r in rows}
    assert len(pick_top(rows, scores, 20, 100)) == expected


def test_errors_use_actual_picks(model):
    rows = synthetic(200, seed=7)
    scores = model.score_many(rows)
    picked = pick_top(rows, scores, 20, 100)
    worst = worst_predictions(rows, scores, picked, n=10)
    # A missed signup is a winner we skipped; a false alarm is a pick with no signup.
    assert worst["missed_signups"] and worst["false_alarms"]
    assert all(r["signup_30d"] == 1 and not r["picked"] for r in worst["missed_signups"])
    assert all(r["signup_30d"] == 0 and r["picked"] for r in worst["false_alarms"])
    assert all("mql_id" not in r for r in worst["missed_signups"] + worst["false_alarms"])


def test_errors_empty_when_every_winner_picked():
    rows = [Lead("a", AS_OF, "p", "social", 1), Lead("b", AS_OF, "p", "social", 1)]
    worst = worst_predictions(rows, {"a": 0.9, "b": 0.8}, picked={"a", "b"})
    assert worst == {"missed_signups": [], "false_alarms": []}


@pytest.mark.parametrize(
    ("contact", "used"),
    [
        (date(2018, 3, 30), True),
        (date(2018, 3, 31), True),  # day 30 is Apr 30, finished before May 1
        (date(2018, 4, 1), False),  # day 30 is May 1 itself, not yet finished
        (date(2018, 4, 30), False),
        (date(2018, 5, 2), False),  # May leads are the final test
    ],
)
def test_may_model_cutoff(contact, used):
    base = synthetic()
    probe = Lead("probe", contact, "probe-page", "probe-source", 1)
    model = train_final_model([*base, probe], CONFIG)
    expected = len(eligible_history(base, date(2018, 5, 1), 30)) + int(used)
    assert model.trained_as_of == "2018-05-01"
    assert model.train_rows == expected
    assert ("probe-source" in model.vocab.origins) is used


def test_segment_table_adds_up(model):
    rows = synthetic(300, seed=3)
    scores = model.score_many(rows)
    picked = pick_top(rows, scores, 20, 100)
    table = segment_table(rows, picked)
    assert sum(r["leads"] for r in table) == 300
    assert sum(r["picked"] for r in table) == len(picked)
    assert any(r["origin"] == "<missing>" for r in table)


def test_training_fingerprint_matches_shared_definition():
    from practice_splits import fingerprint

    rows = synthetic()
    model = train(rows, AS_OF, CONFIG)
    assert model.training_fingerprint == fingerprint(eligible_history(rows, AS_OF, 30))
    assert len(model.training_fingerprint) == 64


def test_save_writes_metadata_and_model_card(model, tmp_path):
    import json

    folder = tmp_path / "v2"
    model.save(folder, metrics={"practice_captured_signups": 43})
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    for key in ("training_fingerprint", "settings", "metrics", "library_versions", "model_sha256"):
        assert key in meta
    assert meta["training_fingerprint"] == model.training_fingerprint
    assert {"python", "torch", "numpy"} <= set(meta["library_versions"])
    card = (folder / "model_card.md").read_text(encoding="utf-8")
    for heading in ("## Intended use", "## Model", "## Data", "## Results", "## Limits"):
        assert heading in card
    assert model.training_fingerprint in card and "practice_captured_signups: 43" in card


def test_old_metadata_without_fingerprint_still_loads(model, tmp_path):
    import json

    folder = tmp_path / "old"
    model.save(folder)
    meta_file = folder / "metadata.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    del meta["training_fingerprint"], meta["library_versions"], meta["metrics"]
    meta_file.write_text(json.dumps(meta), encoding="utf-8")
    assert TorchLeadModel.load(folder).training_fingerprint == ""
    assert "not recorded" in write_model_card(folder).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("as_of", "period_end", "allowed"),
    [
        (date(2018, 2, 1), date(2018, 3, 1), True),
        (date(2018, 3, 1), date(2018, 4, 1), True),  # last lead Mar 31: day 30 is Apr 30
        (date(2018, 4, 1), date(2018, 5, 1), False),  # April outcomes still open on May 1
        (date(2018, 4, 20), date(2018, 4, 21), False),
    ],
)
def test_practice_period_must_finish_before_may(as_of, period_end, allowed):
    if allowed:
        check_practice_period(as_of, period_end, CONFIG)
    else:
        with pytest.raises(ValueError, match="still open"):
            check_practice_period(as_of, period_end, CONFIG)


def test_pick_top_matches_shared_evaluator():
    from evaluation import evaluate_scores

    rows = synthetic(98)
    scores = {r.mql_id: random.Random(r.mql_id).random() for r in rows}
    shared = evaluate_scores("x", rows, scores)
    assert pick_top(rows, scores, 20, 100) == {i for b in shared.batches for i in b.selected_ids}


def test_load_refuses_a_changed_model_file(model, tmp_path):
    folder = tmp_path / "changed"
    model.save(folder)
    with (folder / "model.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="does not match"):
        TorchLeadModel.load(folder)
