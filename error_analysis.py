"""Error analysis helpers (Sonam). Works with scores from any rule or model.

Run it on practice periods only. Looking at May outcomes before the team's choice is
recorded would turn the final test into another validation set.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

from olist_checkpoint import Lead


def worst_predictions(
    rows: list[Lead], scores: dict[str, float], picked: set[str], n: int = 10
) -> dict[str, list[dict]]:
    """Errors judged against the actual review picks.

    missed_signups: leads NOT picked that had a recorded signup within 30 days (lowest scores first).
    false_alarms: leads picked that had no recorded signup within 30 days (highest scores first).
    Lead IDs are left out so the output can go into the report."""

    def view(r: Lead) -> dict:
        return {
            "first_contact_date": r.first_contact_date.isoformat(),
            "origin": r.origin or "<missing>",
            "landing_page_id": r.landing_page_id[:8],  # short prefix only
            "score": round(scores[r.mql_id], 4),
            "picked": r.mql_id in picked,
            "signup_30d": r.signup_30d,
        }

    missed = [r for r in rows if r.signup_30d and r.mql_id not in picked]
    alarms = [r for r in rows if not r.signup_30d and r.mql_id in picked]
    missed.sort(key=lambda r: (scores[r.mql_id], r.mql_id))
    alarms.sort(key=lambda r: (-scores[r.mql_id], r.mql_id))
    return {
        "missed_signups": [view(r) for r in missed[:n]],
        "false_alarms": [view(r) for r in alarms[:n]],
    }


def segment_table(rows: list[Lead], picked: set[str], field: str = "origin") -> list[dict]:
    """Per segment: leads, signups, picks and how many signups the picks captured."""
    stats: dict[str, dict] = defaultdict(lambda: {"leads": 0, "signups": 0, "picked": 0, "captured": 0})
    for r in rows:
        key = (getattr(r, field) or "").strip() or "<missing>"
        s = stats[key]
        s["leads"] += 1
        s["signups"] += r.signup_30d
        if r.mql_id in picked:
            s["picked"] += 1
            s["captured"] += r.signup_30d
    table = []
    for key, s in stats.items():
        missed = s["signups"] - s["captured"]
        table.append({field: key, **s, "missed": missed})
    return sorted(table, key=lambda d: (-d["missed"], d[field]))


def write_csv(table: list[dict], path: Path) -> None:
    if not table:
        raise ValueError("Nothing to write")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
