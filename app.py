"""Gradio app that scores one incoming lead (Bibhash).

Settings come from the "app" section of configs/base.yaml. The environment variables
MODEL_KIND and MODEL_VERSION override them, so the team can switch to the chosen model
without changing code. Bad input and a missing model give a plain message, never a
traceback.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import gradio as gr
import yaml

CONFIG_PATH = Path(os.environ.get("LEADS_CONFIG", "configs/base.yaml"))
KINDS = ("sklearn", "pytorch")
# Lead sources found in the Olist intake file. "unknown" is a real category in the data.
SOURCES = (
    "organic_search",
    "paid_search",
    "social",
    "unknown",
    "direct_traffic",
    "email",
    "referral",
    "other",
    "display",
    "other_publicities",
)
BLANK_SOURCE = "(not recorded)"
DATE_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}")
PAGE_PATTERN = re.compile(r"[0-9a-f]{32}")
EXAMPLE = ["2018-02-01", "social", "88740e65d5d6b056e0cda098e1ea6313"]
SECOND_EXAMPLE = ["2018-02-01", "paid_search", "22c29808c4f815213303f8933030604c"]
BAD_EXAMPLE = ["2018-02-30", "social", "page-12"]

# A scorer takes (first contact date, source, landing page) and returns a chance from 0 to 1.
Scorer = Callable[[date, str, str], float]


class AppError(ValueError):
    """A problem the user can fix. The app shows its message instead of a traceback."""


@dataclass(frozen=True)
class AppSettings:
    model_kind: str
    model_version: str
    average_signup_rate: float


def load_settings(path: Path = CONFIG_PATH, environ: Mapping[str, str] | None = None) -> AppSettings:
    """Read the app settings from the config file, then let environment variables override them."""
    environ = os.environ if environ is None else environ
    path = Path(path)
    if not path.exists():
        raise AppError(f"Settings file {path} not found. Run the app from the repository folder.")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    app = config.get("app") or {}
    kind = (environ.get("MODEL_KIND") or str(app.get("model_kind") or "")).strip()
    version = (environ.get("MODEL_VERSION") or str(app.get("model_version") or "")).strip()
    rate = float(app.get("average_signup_rate", 0))
    if kind not in KINDS:
        raise AppError(f"MODEL_KIND must be one of {', '.join(KINDS)}, not '{kind}'.")
    if not version:
        raise AppError("MODEL_VERSION is empty. Set it to a saved model, for example registry/pytorch-v1.")
    if not 0 < rate < 1:
        raise AppError("average_signup_rate in the app settings must be between 0 and 1.")
    return AppSettings(kind, version, rate)


def check_date(text: str | None) -> date:
    text = (text or "").strip()
    if not text:
        raise AppError("First contact date is missing. Use the form YYYY-MM-DD, for example 2018-02-01.")
    if not DATE_PATTERN.fullmatch(text):
        raise AppError(f"'{text}' is not in the form YYYY-MM-DD, for example 2018-02-01.")
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise AppError(f"'{text}' is not a real date. Use the form YYYY-MM-DD.") from None


def check_source(value: str | None) -> str:
    """Return the source, or "" when it was not recorded."""
    value = (value or "").strip()
    if value in ("", BLANK_SOURCE):
        return ""
    if value.lower() not in SOURCES:
        raise AppError(f"'{value}' is not a lead source in the data. Choose one from the list.")
    return value.lower()


def check_page(value: str | None) -> str:
    """Return the landing page ID in lower case, or "" when it is unknown."""
    value = (value or "").strip().lower()
    if value and not PAGE_PATTERN.fullmatch(value):
        raise AppError(
            "The landing page ID must be 32 letters (a to f) and numbers, or left blank if unknown."
        )
    return value


def check_model_file(model_file: Path, metadata_file: Path) -> None:
    """Refuse a model file whose hash does not match the one saved when it was trained."""
    if not metadata_file.exists():
        raise AppError(f"No {metadata_file.name} next to {model_file}, so the model cannot be checked.")
    expected = json.loads(metadata_file.read_text(encoding="utf-8")).get("model_sha256")
    if not expected:
        raise AppError(f"{metadata_file} has no model_sha256, so the model cannot be checked.")
    actual = hashlib.sha256(model_file.read_bytes()).hexdigest()
    if actual != expected:
        raise AppError(f"{model_file} has changed since it was saved. Retrain it or restore the file.")


def load_scorer(kind: str, version: str) -> tuple[Scorer, str]:
    """Load a saved model and return (scorer, label shown in the app)."""
    path = Path(version)
    if kind == "pytorch":
        model_file = path / "model.pt"
        if not model_file.exists():
            raise AppError(
                f"No saved model at {path}. Set MODEL_VERSION to a folder in registry/, "
                "for example registry/pytorch-v1."
            )
        check_model_file(model_file, path / "metadata.json")
        from pytorch_model import TorchLeadModel

        model = TorchLeadModel.load(path)

        def score(contact: date, origin: str, page: str) -> float:
            return model.score_one(contact.isoformat(), origin, page)

        return score, f"{path.name} (PyTorch, trained on leads up to {model.trained_as_of})"

    if kind == "sklearn":
        if path.is_dir():
            path = path / "model.pkl"
        if not path.is_file():
            raise AppError(
                f"No saved model file at {path}. Set MODEL_VERSION to the saved .pkl file, "
                "for example artifacts/logreg_checkpoint_v1.pkl."
            )
        metadata_file = path.with_name("metadata.json")
        if metadata_file.exists():
            check_model_file(path, metadata_file)
        # Only load pickle files that this project made itself.
        from logreg_model import load_saved_logreg, score_one_lead

        artifact = load_saved_logreg(path)

        def score(contact: date, origin: str, page: str) -> float:
            return score_one_lead(origin, page, contact, artifact=artifact)["signup_30d_probability"]

        return score, f"{artifact.model_version} (scikit-learn)"

    raise AppError(f"MODEL_KIND must be one of {', '.join(KINDS)}, not '{kind}'.")


def model_note(label: str) -> str:
    """Warn viewers when the model in use was trained on made-up leads."""
    if "synthetic" in label.lower():
        return (
            "**Demo model:** trained on synthetic (made-up) leads, so these scores only show how "
            "the app works. The final app will use the model the team chooses."
        )
    return ""


def describe(chance: float, average: float) -> str:
    return (
        f"Chance of a recorded signup within 30 days: {chance:.1%}\n"
        f"The average lead in the data: {average:.1%}, so this lead scores "
        f"{chance / average:.1f} times the average.\n"
        "Use the score to rank leads: review the 20 highest-scoring leads in every 100."
    )


def score_lead(scorer: Scorer, settings: AppSettings, date_text: str, source: str, page: str) -> str:
    """Check the inputs, score the lead and return the text shown in the app."""
    try:
        contact = check_date(date_text)
        origin = check_source(source)
        page_id = check_page(page)
        chance = float(scorer(contact, origin, page_id))
        if not 0 <= chance <= 1:
            raise AppError("The model returned a value outside 0 to 1. Check the saved model.")
    except AppError as error:
        return f"Cannot score this lead: {error}"
    return describe(chance, settings.average_signup_rate)


def build_app(scorer: Scorer, label: str, settings: AppSettings) -> gr.Blocks:
    with gr.Blocks() as demo:
        gr.Markdown(
            "# Which incoming leads should sales review first?\n"
            "Enter what is known when a lead first makes contact. The app returns the chance "
            "of a recorded signup within 30 days. Practice data: Olist marketing funnel "
            "(CC BY-NC-SA 4.0), used as a public stand-in for Anutio's leads."
        )
        note = model_note(label)
        if note:
            gr.Markdown(note)
        with gr.Row():
            date_box = gr.Textbox(label="First contact date (YYYY-MM-DD)", value=EXAMPLE[0])
            source_box = gr.Dropdown(choices=[BLANK_SOURCE, *SOURCES], value=EXAMPLE[1], label="Lead source")
            page_box = gr.Textbox(
                label="Landing page ID (32 letters and numbers, or blank if unknown)",
                value=EXAMPLE[2],
            )
        button = gr.Button("Score this lead", variant="primary")
        result = gr.Textbox(label="Result", lines=4)
        gr.Examples([EXAMPLE, SECOND_EXAMPLE, BAD_EXAMPLE], inputs=[date_box, source_box, page_box])
        gr.Markdown(f"Model in use: {label}")

        def predict(date_text: str, source: str, page: str) -> str:
            return score_lead(scorer, settings, date_text, source, page)

        button.click(predict, inputs=[date_box, source_box, page_box], outputs=result)
    return demo


def main(environ: Mapping[str, str] | None = None) -> None:
    try:
        settings = load_settings(environ=environ)
        scorer, label = load_scorer(settings.model_kind, settings.model_version)
    except AppError as error:
        raise SystemExit(f"Lead app cannot start: {error}") from None
    print(f"Lead app: serving {label}", flush=True)
    if model_note(label):
        print("Lead app: this is a demo model trained on synthetic leads.", flush=True)
    build_app(scorer, label, settings).launch()


if __name__ == "__main__":
    main()
