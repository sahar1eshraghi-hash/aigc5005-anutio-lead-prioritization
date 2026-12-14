"""Synthetic checks for reproduction safeguards."""

import json
import shutil
from pathlib import Path

import pytest

import make_all


def test_protected_snapshot_detects_change(tmp_path, monkeypatch):
    paths = tuple(tmp_path / name for name in ("final.json", "model.pkl", "metadata.json"))
    for path in paths:
        path.write_bytes(b"original")
    monkeypatch.setattr(make_all, "PROTECTED", paths)
    before = make_all.snapshot()
    make_all.verify_preserved(before)
    paths[0].write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        make_all.verify_preserved(before)


def test_reproduction_stops_before_training_on_invalid_original(monkeypatch):
    monkeypatch.setattr(make_all, "verify_implementation", lambda: None)

    def reject():
        raise ValueError("invalid original")

    monkeypatch.setattr(make_all, "verify_original", reject)
    with pytest.raises(ValueError, match="invalid original"):
        make_all.reproduce(Path("unused"))


@pytest.fixture
def original_copies(tmp_path, monkeypatch):
    # Resolve the published Git objects in the real repo but read artifacts only from the copy.
    git_dir = make_all.git("rev-parse", "--absolute-git-dir")
    for path in make_all.PROTECTED:
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    monkeypatch.setenv("GIT_DIR", git_dir)
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return make_all.PROTECTED


def test_published_artifacts_pass_verification(original_copies):
    assert make_all.verify_original() == make_all.snapshot()


@pytest.mark.parametrize("artifact", ["results", "metadata", "model"])
def test_rejects_changes_to_published_files(original_copies, artifact):
    result, model, metadata = original_copies
    if artifact == "results":
        payload = json.loads(result.read_text())
        payload["model"]["captured_signups"] = 0
        result.write_text(json.dumps(payload))
    elif artifact == "metadata":
        payload = json.loads(metadata.read_text())
        payload["training_rows"] += 1
        metadata.write_text(json.dumps(payload))
    else:
        model.write_bytes(model.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="differs from the published May artifact"):
        make_all.verify_original()


def test_final_model_card_is_reproducible(tmp_path):
    folder = make_all.PROTECTED[2].parent
    shutil.copyfile(folder / "model.metadata.json", tmp_path / "model.metadata.json")
    make_all.write_logreg_card(tmp_path)
    card = (tmp_path / "model_card.md").read_text(encoding="utf-8")
    assert card == (folder / "model_card.md").read_text(encoding="utf-8")
    assert [line for line in card.splitlines() if line.startswith("## ")] == [
        "## Intended use",
        "## Model",
        "## Data",
        "## Results",
        "## Limits",
    ]


def test_reproduction_card_distinguishes_original_may_score(tmp_path):
    meta = json.loads(make_all.PROTECTED[2].read_text(encoding="utf-8"))
    meta.update(model_version="example-refit", reproduction_only=True, model_sha256="a" * 64)
    (tmp_path / "model.metadata.json").write_text(json.dumps(meta))
    make_all.write_logreg_card(tmp_path)
    card = (tmp_path / "model_card.md").read_text(encoding="utf-8")
    assert "example-refit" in card and meta["model_sha256"] in card
    assert "`logreg-final-v1` once" in card
    assert "no separate May score" in card
