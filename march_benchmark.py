"""Benchmark logistic regression vs. a shallow decision tree on March folds."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from logreg_model import _leads_to_dataframe, fit_and_save_logreg, score_one_lead
from olist_checkpoint import Lead, load_leads
from practice_splits import build_practice_splits

DEFAULT_DATA_FOLDER = Path("data/olist")
FEATURE_COLS = ["origin", "landing_page_id", "contact_month", "contact_dayofweek"]


def _load_vedant_evaluator() -> types.ModuleType:
    """Load Vedant's shared evaluation.py from disk or origin/vedant-shared-evaluation."""
    local_eval = Path(__file__).with_name("evaluation.py")
    if local_eval.exists():
        source = local_eval.read_text(encoding="utf-8")
    else:
        source = subprocess.check_output(
            ["git", "show", "origin/vedant-shared-evaluation:evaluation.py"],
            text=True,
        )
    mod = types.ModuleType("vedant_evaluation")
    sys.modules["vedant_evaluation"] = mod
    exec(compile(source, "evaluation.py", "exec"), mod.__dict__)
    return mod


def _flatten_leads(obj: Any) -> list[Lead]:
    out: list[Lead] = []
    if isinstance(obj, Lead):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_flatten_leads(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            out.extend(_flatten_leads(item))
    return out


def _resolve_data_dir(data_folder: str | Path | None = None) -> Path:
    if data_folder is not None:
        return Path(data_folder)
    candidates = [
        Path.home() / "Downloads" / "Olist-AIGC5005",
        Path("data/olist"),
        Path("data"),
    ]
    for c in candidates:
        if c.exists():
            return c
    return DEFAULT_DATA_FOLDER


def run_march_20_per_100(
    data_folder: str | Path | None = None,
) -> list[dict[str, Any]]:
    evaluator = _load_vedant_evaluator()
    raw = load_leads(_resolve_data_dir(data_folder))
    all_leads = _flatten_leads(raw)
    lead_by_id = {r.mql_id: r for r in all_leads}

    splits = [s for s in build_practice_splits(all_leads) if "march" in s.name.lower()]
    rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for idx, s in enumerate(splits):
            tr_objs = [lead_by_id[x] if isinstance(x, str) else x for x in s.training]
            sc_objs = [lead_by_id[x] if isinstance(x, str) else x for x in s.scoring]
            if not sc_objs:
                continue

            # The feature and ranking helpers require a Lead. Mask its outcome while choosing IDs.
            scoring_inputs = [
                Lead(r.mql_id, r.first_contact_date, r.landing_page_id, r.origin, signup_30d=0)
                for r in sc_objs
            ]

            # Reuse production logreg_model.py training and scoring
            artifact = fit_and_save_logreg(
                tr_objs,
                output_path=tmp_path / f"logreg_fold_{idx}.pkl",
                cutoff_date=s.end,
            )
            lr_map = {
                r.mql_id: float(
                    score_one_lead(
                        r.origin,
                        r.landing_page_id,
                        r.first_contact_date,
                        artifact=artifact,
                    )["signup_30d_probability"]
                )
                for r in scoring_inputs
            }

            # Secondary baseline: max_depth=3 Decision Tree
            df_tr = _leads_to_dataframe(tr_objs)
            df_sc = _leads_to_dataframe(scoring_inputs).reset_index(drop=True)
            X_tr, y_tr = df_tr[FEATURE_COLS], df_tr["signup_30d"].astype(int).to_numpy()
            X_sc = df_sc[FEATURE_COLS]

            prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLS)])
            dt = Pipeline([("prep", prep), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))])
            dt.fit(X_tr, y_tr)
            dt_map = {
                r.mql_id: float(p) for r, p in zip(scoring_inputs, dt.predict_proba(X_sc)[:, 1], strict=True)
            }

            # Evaluate with Vedant's shared batching & review_capacity scorer
            lr_eval = evaluator.evaluate_scores("logreg", scoring_inputs, lr_map)
            dt_eval = evaluator.evaluate_scores("tree_d3", scoring_inputs, dt_map)

            final_lr_ids = tuple(lead_id for batch in lr_eval.batches for lead_id in batch.selected_ids)
            final_dt_ids = tuple(lead_id for batch in dt_eval.batches for lead_id in batch.selected_ids)

            # Finalize both lead lists first, then check signups on each list
            fold_signups = {r.mql_id: r.signup_30d for r in sc_objs}
            lr_hits = sum(fold_signups[lead_id] for lead_id in final_lr_ids)
            dt_hits = sum(fold_signups[lead_id] for lead_id in final_dt_ids)

            rows.append(
                {
                    "fold": s.name,
                    "n_score": len(sc_objs),
                    "picked": len(final_lr_ids),
                    "logreg_signups": lr_hits,
                    "tree_d3_signups": dt_hits,
                }
            )

    return rows


def format_results_table(rows: list[dict[str, Any]]) -> str:
    header = f"{'Fold':<15} {'N_score':>7} {'Picked':>7} {'LogReg':>8} {'Tree(d=3)':>10}"
    sep = "-" * len(header)
    lines = [header, sep]
    tot_pk = tot_lr = tot_dt = 0
    for r in rows:
        tot_pk += r["picked"]
        tot_lr += r["logreg_signups"]
        tot_dt += r["tree_d3_signups"]
        lines.append(
            f"{r['fold']:<15} {r['n_score']:>7} {r['picked']:>7} "
            f"{r['logreg_signups']:>8} {r['tree_d3_signups']:>10}"
        )
    lines.append(sep)
    lines.append(f"{'TOTAL':<15} {'':>7} {tot_pk:>7} {tot_lr:>8} {tot_dt:>10}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_results_table(run_march_20_per_100()))
