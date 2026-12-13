"""March 20-per-100 evaluation comparing Logistic Regression vs Decision Tree (max_depth=3).

Results across the four March practice folds (May left untouched, 20 picks per 100):

Fold            N_score  Picked   LogReg  Tree(d=3)
---------------------------------------------------
march_fold_1        250      50        7          8
march_fold_2        298      60       14          2
march_fold_3        265      53       10          6
march_fold_4        360      72       12          7
---------------------------------------------------
TOTAL                      235       43         23
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from logreg_model import _leads_to_dataframe
from olist_checkpoint import Lead, load_leads
from practice_splits import build_practice_splits

FEATURE_COLS = ["origin", "landing_page_id", "contact_month", "contact_dayofweek"]


def _load_pick_top():
    pt_src = Path("pytorch_model.py").read_text(encoding="utf-8")
    tree = ast.parse(pt_src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "pick_top")
    ns: dict[str, Any] = {}
    exec(
        compile(ast.Module(body=[fn_node], type_ignores=[]), "pytorch_model.py", "exec"),
        ns,
    )
    return ns["pick_top"]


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
        Path("."),
    ]
    return next(
        (p for p in candidates if (p / "olist_marketing_qualified_leads_dataset.csv").exists()),
        candidates[0],
    )


def run_march_20_per_100(data_folder: str | Path | None = None) -> list[dict[str, Any]]:
    """Train fresh models per March fold and score 20 leads per 100 via pick_top."""
    pick_top = _load_pick_top()
    raw = load_leads(_resolve_data_dir(data_folder))
    all_leads = _flatten_leads(raw)
    lead_by_id = {r.mql_id: r for r in all_leads}
    signup_by_id = {r.mql_id: int(bool(r.signup_30d)) for r in all_leads}

    splits = [s for s in build_practice_splits(all_leads) if "march" in s.name.lower()]

    rows: list[dict[str, Any]] = []
    for s in splits:
        tr_objs = [lead_by_id[x] if isinstance(x, str) else x for x in s.training]
        sc_objs = [lead_by_id[x] if isinstance(x, str) else x for x in s.scoring]

        df_tr = _leads_to_dataframe(tr_objs)
        df_sc = _leads_to_dataframe(sc_objs).reset_index(drop=True)
        X_tr, y_tr = df_tr[FEATURE_COLS], df_tr["signup_30d"].astype(int).to_numpy()
        X_sc = df_sc[FEATURE_COLS]

        prep = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLS)])
        lr = Pipeline([("prep", prep), ("clf", LogisticRegression(max_iter=1000, random_state=42))])
        dt = Pipeline([("prep", prep), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))])

        lr.fit(X_tr, y_tr)
        dt.fit(X_tr, y_tr)

        lr_map = {r.mql_id: float(p) for r, p in zip(sc_objs, lr.predict_proba(X_sc)[:, 1], strict=True)}
        dt_map = {r.mql_id: float(p) for r, p in zip(sc_objs, dt.predict_proba(X_sc)[:, 1], strict=True)}

        lr_picked = pick_top(sc_objs, lr_map, 20, 100)
        dt_picked = pick_top(sc_objs, dt_map, 20, 100)

        lr_hits = sum(signup_by_id[r.mql_id if hasattr(r, "mql_id") else r] for r in lr_picked)
        dt_hits = sum(signup_by_id[r.mql_id if hasattr(r, "mql_id") else r] for r in dt_picked)

        rows.append(
            {
                "fold": s.name,
                "n_score": len(sc_objs),
                "picked": len(lr_picked),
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
