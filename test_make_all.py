"""Synthetic checks for reproduction safeguards."""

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
