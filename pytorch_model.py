"""Small PyTorch lead-ranking model (Sonam). Uses only intake fields known at first contact.

Inputs: origin, landing_page_id and weekday of first_contact_date. Each gets a small
embedding; a one-hidden-layer network outputs a signup probability. History is filtered
with the same rule as Sahar's baselines: a lead is used only once its 30-day window has
finished before the scoring date.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from olist_checkpoint import Lead, load_leads, source_rule

MISSING = "<missing>"
RARE = "<rare>"
UNSEEN = "<unseen>"
CONFIG_PATH = Path(os.environ.get("LEADS_CONFIG", "configs/base.yaml"))


def load_config(path: Path = CONFIG_PATH) -> dict:
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eligible_history(rows: list[Lead], as_of: date, window_days: int) -> list[Lead]:
    """Leads whose whole label window ended before as_of (same test as Sahar's rules)."""
    return [row for row in rows if (as_of - row.first_contact_date).days > window_days]


def _clean(value: str | None) -> str:
    value = (value or "").strip()
    return value or MISSING


@dataclass
class Vocab:
    origins: list[str]
    pages: list[str]

    @classmethod
    def fit(cls, rows: list[Lead], min_page_leads: int) -> Vocab:
        origins = sorted({_clean(r.origin) for r in rows})
        counts = Counter(_clean(r.landing_page_id) for r in rows)
        pages = sorted(p for p, n in counts.items() if n >= min_page_leads and p != MISSING)
        return cls([UNSEEN, *origins], [UNSEEN, RARE, MISSING, *pages])

    def encode(self, origin: str | None, page: str | None, contact: date) -> tuple[int, int, int]:
        o = _clean(origin)
        o_idx = self.origins.index(o) if o in self.origins else 0
        p = _clean(page)
        if p in self.pages:
            p_idx = self.pages.index(p)
        else:
            # A page seen too rarely in history and a page never seen are both treated as rare.
            p_idx = self.pages.index(RARE)
        return o_idx, p_idx, contact.weekday()


class LeadNet(nn.Module):
    def __init__(self, n_origins: int, n_pages: int, embed_dim: int, hidden: int):
        super().__init__()
        self.origin = nn.Embedding(n_origins, embed_dim)
        self.page = nn.Embedding(n_pages, embed_dim)
        self.weekday = nn.Embedding(7, embed_dim)
        self.head = nn.Sequential(nn.Linear(3 * embed_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.origin(x[:, 0]), self.page(x[:, 1]), self.weekday(x[:, 2])], dim=1)
        return self.head(z).squeeze(1)


@dataclass
class TorchLeadModel:
    vocab: Vocab
    net: LeadNet
    settings: dict
    trained_as_of: str
    train_rows: int

    def _tensor(self, rows: list[tuple[str | None, str | None, date]]) -> torch.Tensor:
        return torch.tensor([self.vocab.encode(*r) for r in rows], dtype=torch.long)

    def score_many(self, rows: list[Lead]) -> dict[str, float]:
        x = self._tensor([(r.origin, r.landing_page_id, r.first_contact_date) for r in rows])
        self.net.eval()
        with torch.no_grad():
            probs = torch.sigmoid(self.net(x)).tolist()
        return {r.mql_id: p for r, p in zip(rows, probs, strict=True)}

    def score_one(self, first_contact_date: str, origin: str | None, landing_page_id: str | None) -> float:
        """Score one intake record (for the app). Raises ValueError on a bad date."""
        contact = date.fromisoformat(first_contact_date)
        self.net.eval()
        with torch.no_grad():
            return float(torch.sigmoid(self.net(self._tensor([(origin, landing_page_id, contact)])))[0])

    def save(self, folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=False)  # never overwrite a version
        model_file = folder / "model.pt"
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "origins": self.vocab.origins,
                "pages": self.vocab.pages,
                "settings": self.settings,
            },
            model_file,
        )
        meta = {
            "model": "pytorch_embedding_mlp",
            "trained_as_of": self.trained_as_of,
            "train_rows": self.train_rows,
            "settings": self.settings,
            "torch_version": torch.__version__,
            "model_sha256": hashlib.sha256(model_file.read_bytes()).hexdigest(),
        }
        (folder / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return model_file

    @classmethod
    def load(cls, folder: Path) -> TorchLeadModel:
        model_file = Path(folder) / "model.pt"
        if not model_file.exists():
            raise FileNotFoundError(f"No saved model at {model_file}")
        blob = torch.load(model_file, weights_only=True)
        s = blob["settings"]
        vocab = Vocab(blob["origins"], blob["pages"])
        net = LeadNet(len(vocab.origins), len(vocab.pages), s["embed_dim"], s["hidden"])
        net.load_state_dict(blob["state_dict"])
        meta = json.loads((Path(folder) / "metadata.json").read_text(encoding="utf-8"))
        return cls(vocab, net, s, meta["trained_as_of"], meta["train_rows"])


def train(history: list[Lead], as_of: date, config: dict) -> TorchLeadModel:
    """Fit on eligible history only. `history` must already exclude the final-test month."""
    s = config["pytorch"]
    set_seed(config["seed"])
    rows = eligible_history(history, as_of, config["window_days"])
    if not rows:
        raise ValueError("No eligible historical leads with a completed 30-day window")
    vocab = Vocab.fit(rows, s["min_page_leads"])
    net = LeadNet(len(vocab.origins), len(vocab.pages), s["embed_dim"], s["hidden"])
    x = torch.tensor(
        [vocab.encode(r.origin, r.landing_page_id, r.first_contact_date) for r in rows], dtype=torch.long
    )
    y = torch.tensor([float(r.signup_30d) for r in rows])
    optimiser = torch.optim.Adam(net.parameters(), lr=s["learning_rate"], weight_decay=s["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss()
    net.train()
    for _ in range(s["epochs"]):  # full-batch: a few thousand rows fit in memory
        optimiser.zero_grad()
        loss = loss_fn(net(x), y)
        loss.backward()
        optimiser.step()
    return TorchLeadModel(vocab, net, dict(s), as_of.isoformat(), len(rows))


def train_final_model(leads: list[Lead], config: dict) -> TorchLeadModel:
    """Model for the May decision: learns only from leads whose full 30-day window finished
    before the final-test start (May 1, 2018), so it uses nothing a team could not know then."""
    final_start = date.fromisoformat(config["final_test_start"])
    history = [r for r in leads if r.first_contact_date < final_start]
    return train(history, final_start, config)


def pick_top(rows: list[Lead], scores: dict[str, float], spots: int, batch_size: int) -> set[str]:
    """Placeholder batching until Vedant's shared scorer is merged: chronological batches of
    `batch_size`, highest scores first, ties broken by mql_id."""
    ordered = sorted(rows, key=lambda r: (r.first_contact_date, r.mql_id))
    picked: set[str] = set()
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        k = round(spots * len(batch) / batch_size)
        best = sorted(batch, key=lambda r: (-scores[r.mql_id], r.mql_id))[:k]
        picked.update(r.mql_id for r in best)
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description="PyTorch practice run, or the model for the May decision.")
    parser.add_argument("data_folder", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--as-of", help="Practice: score the month starting here, e.g. 2018-04-01")
    mode.add_argument(
        "--final-model",
        action="store_true",
        help="Train on leads whose 30 days finished before May 1 and save it. Never scores May.",
    )
    parser.add_argument("--save", type=Path, help="New registry folder (never an existing one)")
    args = parser.parse_args()

    if args.save and args.save.exists():
        raise SystemExit(f"{args.save} already exists. Choose a new version folder.")
    if args.final_model and not args.save:
        raise SystemExit("--final-model needs --save with a new folder, e.g. registry/pytorch-may-decision")

    config = load_config()
    leads, _ = load_leads(args.data_folder)

    if args.final_model:
        model = train_final_model(leads, config)
        print(
            f"trained on {model.train_rows} leads with 30-day windows finished before {model.trained_as_of}"
        )
        print(f"saved {model.save(args.save)}")
        return

    as_of = date.fromisoformat(args.as_of)
    final_start = date.fromisoformat(config["final_test_start"])
    period_end = date(as_of.year + as_of.month // 12, as_of.month % 12 + 1, 1)
    if period_end > final_start:
        raise SystemExit("This practice run would touch the reserved May 2018 leads.")

    history = [r for r in leads if r.first_contact_date < as_of]
    scoring = [r for r in leads if as_of <= r.first_contact_date < period_end]
    model = train(history, as_of, config)
    torch_scores = model.score_many(scoring)
    src = source_rule(history, as_of=as_of)
    source_scores = {r.mql_id: src.score(r.origin) for r in scoring}

    spots, size = config["review_spots"], config["batch_size"]
    labels = {r.mql_id: r.signup_30d for r in scoring}
    for name, scores in [("source rule", source_scores), ("pytorch", torch_scores)]:
        found = sum(labels[i] for i in pick_top(scoring, scores, spots, size))
        print(f"{name}: {found} signups in picks; {100 * found / len(scoring):.2f} per 100 leads")
    print(f"scoring leads: {len(scoring)}, signups available: {sum(labels.values())}")
    if args.save:
        print(f"saved {model.save(args.save)}")


if __name__ == "__main__":
    main()
