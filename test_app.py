"""Tests for Bibhash's Gradio app: input checks, settings and model loading."""

import shutil
from datetime import date
from pathlib import Path

import pytest

from app import (
    BLANK_SOURCE,
    EXAMPLE,
    AppError,
    AppSettings,
    check_date,
    check_page,
    check_source,
    describe,
    load_scorer,
    load_settings,
    model_note,
    score_lead,
)

ROOT = Path(__file__).parent
SETTINGS = AppSettings("sklearn", "artifacts/logreg_checkpoint_v1.pkl", 0.0693)
GOOD_PAGE = "88740e65d5d6b056e0cda098e1ea6313"


def fake_scorer(contact: date, origin: str, page: str) -> float:
    return 0.14


@pytest.mark.parametrize("bad", ["", "   ", "2018-02-30", "2018-13-01", "01/02/2018", "20180201", "tomorrow"])
def test_bad_dates_are_refused(bad):
    with pytest.raises(AppError, match="YYYY-MM-DD"):
        check_date(bad)


def test_good_date_is_read():
    assert check_date(" 2018-02-01 ") == date(2018, 2, 1)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("social", "social"),
        ("Paid_Search", "paid_search"),
        ("unknown", "unknown"),
        (BLANK_SOURCE, ""),
        (None, ""),
    ],
)
def test_sources_are_cleaned(given, expected):
    assert check_source(given) == expected


@pytest.mark.parametrize("bad", ["facebook", "tiktok", "social media"])
def test_unknown_sources_are_refused(bad):
    with pytest.raises(AppError, match="not a lead source"):
        check_source(bad)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (GOOD_PAGE, GOOD_PAGE),
        (GOOD_PAGE.upper(), GOOD_PAGE),
        (f"  {GOOD_PAGE} ", GOOD_PAGE),
        ("", ""),
        (None, ""),
    ],
)
def test_landing_pages_are_cleaned(given, expected):
    assert check_page(given) == expected


@pytest.mark.parametrize("bad", ["page-12", GOOD_PAGE[:-1], GOOD_PAGE + "0", "z" * 32])
def test_bad_landing_pages_are_refused(bad):
    with pytest.raises(AppError, match="32 letters"):
        check_page(bad)


def test_bad_input_gives_a_message_not_an_error():
    text = score_lead(fake_scorer, SETTINGS, "2018-02-30", "social", GOOD_PAGE)
    assert text.startswith("Cannot score this lead:")


def test_good_input_gives_chance_and_comparison():
    text = score_lead(fake_scorer, SETTINGS, *EXAMPLE)
    assert "14.0%" in text and "2.0 times the average" in text


def test_synthetic_demo_only_shows_a_ranking_score():
    text = score_lead(fake_scorer, SETTINGS, *EXAMPLE, synthetic_demo=True)
    assert "Demo ranking score: 0.140" in text
    assert all(word not in text.lower() for word in ("%", "chance", "average"))


def test_score_outside_0_to_1_is_refused():
    text = score_lead(lambda *_: 1.7, SETTINGS, *EXAMPLE)
    assert text.startswith("Cannot score this lead:")


def test_describe_rounds_to_one_decimal():
    assert "Chance of a recorded signup within 30 days: 6.9%" in describe(0.0693, 0.0693)


def write_config(tmp_path: Path, kind: str = "pytorch", version: str = "registry/pytorch-v1") -> Path:
    path = tmp_path / "base.yaml"
    path.write_text(
        f"app:\n  model_kind: {kind}\n  model_version: {version}\n  average_signup_rate: 0.0693\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize(
    ("environ", "kind", "version"),
    [
        ({}, "pytorch", "registry/pytorch-v1"),
        ({"MODEL_VERSION": "registry/pytorch-v2"}, "pytorch", "registry/pytorch-v2"),
        (
            {"MODEL_KIND": "sklearn", "MODEL_VERSION": "registry/tree-v1/model.pkl"},
            "sklearn",
            "registry/tree-v1/model.pkl",
        ),
        ({"MODEL_VERSION": ""}, "pytorch", "registry/pytorch-v1"),
    ],
)
def test_environment_overrides_config(tmp_path, environ, kind, version):
    settings = load_settings(write_config(tmp_path), environ)
    assert (settings.model_kind, settings.model_version) == (kind, version)


def test_unknown_model_kind_is_refused(tmp_path):
    with pytest.raises(AppError, match="MODEL_KIND"):
        load_settings(write_config(tmp_path), {"MODEL_KIND": "xgboost"})


def test_missing_settings_file_is_clear(tmp_path):
    with pytest.raises(AppError, match="not found"):
        load_settings(tmp_path / "nope.yaml", {})


def test_missing_model_gives_clear_message(tmp_path):
    with pytest.raises(AppError, match="No saved model"):
        load_scorer("pytorch", str(tmp_path / "pytorch-v9"))


def test_changed_model_file_is_refused(tmp_path):
    folder = tmp_path / "pytorch-v1"
    shutil.copytree(ROOT / "registry" / "pytorch-v1", folder)
    with (folder / "model.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(AppError, match="has changed"):
        load_scorer("pytorch", str(folder))


@pytest.mark.parametrize("kind", ["sklearn", "pytorch"])
@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        (None, "Missing model metadata"),
        (b"{", "Cannot read model metadata"),
        (b"\xff", "Cannot read model metadata"),
        (b"[]", "valid 64-digit"),
        (b'{"model_sha256":"123"}', "valid 64-digit"),
    ],
)
def test_unusable_metadata_gives_clear_startup_error(tmp_path, kind, metadata, message):
    model = tmp_path / ("model.pkl" if kind == "sklearn" else "model.pt")
    model.write_bytes(b"test file")
    if metadata is not None:
        (tmp_path / "metadata.json").write_bytes(metadata)
    with pytest.raises(AppError, match=message):
        load_scorer(kind, str(tmp_path))


def test_sklearn_rejects_changed_file_before_loading(tmp_path):
    model = tmp_path / "example.pkl"
    model.write_bytes(b"changed")
    model.with_suffix(".metadata.json").write_text('{"model_sha256":"' + "0" * 64 + '"}', encoding="utf-8")
    with pytest.raises(AppError, match="has changed"):
        load_scorer("sklearn", str(model))


def test_saved_pytorch_model_scores_the_example_between_0_and_1():
    pytest.importorskip("torch")
    scorer, label = load_scorer("pytorch", str(ROOT / "registry" / "pytorch-v1"))
    chance = scorer(date(2018, 2, 1), "social", GOOD_PAGE)
    assert 0 <= chance <= 1
    assert "pytorch-v1" in label


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_joe_checkpoint_model_scores_the_example_between_0_and_1():
    scorer, label = load_scorer("sklearn", str(ROOT / "artifacts" / "logreg_checkpoint_v1.pkl"))
    chance = scorer(date(2018, 2, 1), "social", GOOD_PAGE)
    assert 0 <= chance <= 1
    assert "synthetic" in label


def test_missing_sklearn_model_gives_clear_message(tmp_path):
    with pytest.raises(AppError, match="No saved model file"):
        load_scorer("sklearn", str(tmp_path / "logreg_v9.pkl"))


@pytest.mark.parametrize(
    ("label", "has_note"),
    [
        ("logreg-v1-checkpoint-synthetic (scikit-learn)", True),
        ("pytorch-v1 (PyTorch, trained on leads up to 2018-04-01)", False),
        ("logreg-v2 (scikit-learn)", False),
    ],
)
def test_demo_note_only_for_synthetic_models(label, has_note):
    assert bool(model_note(label)) == has_note


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_final_model_scores_the_example_with_no_demo_note():
    scorer, label = load_scorer("sklearn", str(ROOT / "registry" / "logreg-final-v1"))
    chance = scorer(date(2018, 2, 1), "social", GOOD_PAGE)
    assert 0 <= chance <= 1
    assert label == "logreg-final-v1 (scikit-learn)"
    assert model_note(label) == ""


def test_default_settings_load_the_final_model():
    settings = load_settings(environ={})
    assert (settings.model_kind, settings.model_version) == ("sklearn", "registry/logreg-final-v1")
