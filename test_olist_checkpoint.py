"""Run with python -m unittest -v from the checkpoint folder."""

import csv
import tempfile
import unittest
from datetime import date
from pathlib import Path

from olist_checkpoint import (
    DEALS_FILE,
    INPUT_COLUMNS,
    LEADS_FILE,
    Lead,
    landing_page_rule,
    load_leads,
    source_rule,
)


class IntakeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.intake = [
            [key, "2018-01-01", "page", "social"]
            for key in ["same", "last", "late", "unmatched", "backwards"]
        ]
        self.deals = [
            ["same", "2018-01-01 23:59:00"],
            ["last", "2018-01-31 23:59:00"],
            ["late", "2018-02-01 00:00:00"],
            ["backwards", "2017-12-31 12:00:00"],
        ]
        self.save()

    def save(self):
        for name, header, rows in [
            (LEADS_FILE, ["mql_id", *INPUT_COLUMNS], self.intake),
            (DEALS_FILE, ["mql_id", "won_date"], self.deals),
        ]:
            with (self.folder / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(rows)

    def test_calendar_day_boundaries_and_unmatched(self):
        leads, audit = load_leads(self.folder)
        labels = {row.mql_id: row.signup_30d for row in leads}
        self.assertEqual(labels, {"same": 1, "last": 1, "late": 0, "unmatched": 0})
        self.assertEqual(audit["wins dated before contact (excluded)"], 1)
        self.assertEqual(audit["unmatched leads"], 1)

    def test_duplicate_intake(self):
        self.intake.append(self.intake[0])
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_leads(self.folder)

    def test_duplicate_deal(self):
        self.deals.append(self.deals[0])
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            load_leads(self.folder)

    def test_unlinked_deal(self):
        self.deals.append(["absent", "2018-01-01"])
        self.save()
        with self.assertRaisesRegex(ValueError, "missing from intake"):
            load_leads(self.folder)


class RuleTests(unittest.TestCase):
    def setUp(self):
        self.scoring_date = date(2018, 2, 1)
        mature = date(2018, 1, 1)
        self.rows = [Lead(str(i), mature, "page-A", "social", 1) for i in range(19)] + [
            Lead(str(19 + i), mature, "page-B", "email", 0) for i in range(20)
        ]
        # Day 30 is still open for this lead. Including it would promote page-A.
        self.rows.append(Lead("open", date(2018, 1, 2), "page-A", "social", 1))
        self.rows.append(Lead("future", date(2018, 2, 2), "page-B", "email", 1))
        self.rows.append(Lead("blank", mature, "", "", 0))

    def test_19_completed_leads_use_overall_rate(self):
        for build_rule, key in [(source_rule, "social"), (landing_page_rule, "page-A")]:
            with self.subTest(group=key):
                rule = build_rule(self.rows, self.scoring_date)
                self.assertEqual(rule.score(key), 19 / 40)

    def test_20_completed_leads_use_group_rate(self):
        for build_rule, key in [(source_rule, "email"), (landing_page_rule, "page-B")]:
            with self.subTest(group=key):
                rule = build_rule(self.rows, self.scoring_date)
                self.assertEqual(rule.score(key), 0)

    def test_blank_and_unseen_groups_use_overall_rate(self):
        for build_rule in (source_rule, landing_page_rule):
            rule = build_rule(self.rows, self.scoring_date)
            for key in ("", None, "unseen"):
                with self.subTest(rule=build_rule.__name__, group=key):
                    self.assertEqual(rule.score(key), 19 / 40)

    def test_no_eligible_history(self):
        with self.assertRaisesRegex(ValueError, "No eligible"):
            source_rule([], date(2018, 2, 1))


if __name__ == "__main__":
    unittest.main()
