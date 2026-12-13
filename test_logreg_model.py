"""Unit tests for the checkpoint logistic regression model and single-lead scorer."""

from datetime import date
from pathlib import Path

from logreg_model import (
    _synthetic_leads,
    fit_and_save_logreg,
    load_saved_logreg,
    score_one_lead,
)


def test_score_one_lead_uses_saved_artifact(tmp_path: Path) -> None:
    model_path = tmp_path / "logreg_test.pkl"
    fit_and_save_logreg(
        _synthetic_leads(n=120),
        output_path=model_path,
        model_version="logreg-test-v1",
    )

    loaded = load_saved_logreg(model_path)
    assert loaded.model_version == "logreg-test-v1"

    result = score_one_lead(
        origin="paid_search",
        landing_page_id="unseen_landing_page_123",
        first_contact_date=date(2018, 2, 15),
        model_path=model_path,
    )

    assert set(result.keys()) == {"signup_30d_probability", "model_version"}
    assert result["model_version"] == "logreg-test-v1"
    assert 0.0 <= result["signup_30d_probability"] <= 1.0


def test_score_one_lead_handles_missing_and_string_date(tmp_path: Path) -> None:
    model_path = tmp_path / "logreg_missing.pkl"
    fit_and_save_logreg(_synthetic_leads(n=80), output_path=model_path)

    result = score_one_lead(
        origin=None,
        landing_page_id="",
        first_contact_date="2018-03-01",
        model_path=model_path,
    )

    assert 0.0 <= result["signup_30d_probability"] <= 1.0
