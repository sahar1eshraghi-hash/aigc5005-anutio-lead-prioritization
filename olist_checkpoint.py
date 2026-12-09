"""Olist intake, 30-day labels and historical source and landing-page baselines (Python 3.11+)."""

import argparse
import csv
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path


WINDOW_DAYS = 30
MIN_GROUP_LEADS = 20
LEADS_FILE = "olist_marketing_qualified_leads_dataset.csv"
DEALS_FILE = "olist_closed_deals_dataset.csv"
INPUT_COLUMNS = ("first_contact_date", "landing_page_id", "origin")


@dataclass(frozen=True)
class Lead:
    mql_id: str
    first_contact_date: date
    landing_page_id: str
    origin: str
    signup_30d: int


@dataclass(frozen=True)
class SourceRule:
    rates: dict[str, float]
    overall_rate: float

    def score(self, origin: str | None) -> float:
        return self.rates.get((origin or "").strip(), self.overall_rate)


def read_unique(path: Path, required: tuple[str, ...]) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        rows = {}
        for line, row in enumerate(reader, start=2):
            lead_id = (row["mql_id"] or "").strip()
            if not lead_id or lead_id in rows:
                raise ValueError(f"{path.name} line {line}: blank or duplicate lead ID")
            rows[lead_id] = row
        return rows


def load_leads(folder: Path) -> tuple[list[Lead], dict[str, int]]:
    intake = read_unique(folder / LEADS_FILE, ("mql_id", *INPUT_COLUMNS))
    deals = read_unique(folder / DEALS_FILE, ("mql_id", "won_date"))
    if deals.keys() - intake.keys():
        raise ValueError("Closed-deal file contains a lead ID missing from intake")

    leads = []
    excluded = 0
    for lead_id, row in intake.items():
        contact = date.fromisoformat(row["first_contact_date"])
        signup = 0
        if lead_id in deals:
            won = datetime.fromisoformat(deals[lead_id]["won_date"]).date()
            elapsed = (won - contact).days
            if elapsed < 0:
                excluded += 1
                continue
            signup = int(elapsed <= WINDOW_DAYS)
        leads.append(Lead(lead_id, contact, row["landing_page_id"], row["origin"], signup))

    audit = {
        "intake leads": len(intake),
        "matched recorded deals": len(deals),
        "unmatched leads": len(intake) - len(deals),
        "wins dated before contact (excluded)": excluded,
        "usable leads": len(leads),
        "recorded signups within 30 days": sum(row.signup_30d for row in leads),
    }
    return leads, audit


def source_rule(practice_rows: list[Lead], as_of: date) -> SourceRule:
    return _historical_rule(practice_rows, as_of, "origin")


def landing_page_rule(practice_rows: list[Lead], as_of: date) -> SourceRule:
    return _historical_rule(practice_rows, as_of, "landing_page_id")


def _historical_rule(practice_rows: list[Lead], as_of: date, field: str) -> SourceRule:
    """Use only supplied history with day 30 finished before the scoring date."""
    totals = Counter()
    wins = Counter()
    eligible_count = 0
    eligible_wins = 0
    for row in practice_rows:
        if (as_of - row.first_contact_date).days <= WINDOW_DAYS:
            continue
        eligible_count += 1
        eligible_wins += row.signup_30d
        group = getattr(row, field).strip()
        if group:
            totals[group] += 1
            wins[group] += row.signup_30d

    if not eligible_count:
        raise ValueError("No eligible historical leads with a completed 30-day window")
    rates = {
        group: wins[group] / count
        for group, count in totals.items()
        if count >= MIN_GROUP_LEADS
    }
    return SourceRule(rates, eligible_wins / eligible_count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_folder", type=Path, help="Folder containing both official CSVs")
    parser.add_argument("--export", type=Path, help="New local CSV path for labelled leads")
    args = parser.parse_args()
    leads, audit = load_leads(args.data_folder)
    for name, count in audit.items():
        print(f"{name}: {count:,}")
    if args.export:
        with args.export.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("mql_id", *INPUT_COLUMNS, "signup_30d"))
            writer.writeheader()
            writer.writerows(asdict(row) for row in leads)
        print(f"Labelled leads saved to {args.export}")


if __name__ == "__main__":
    main()
