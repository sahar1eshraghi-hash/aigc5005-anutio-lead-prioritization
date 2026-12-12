from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from logreg_model import _leads_to_dataframe, load_saved_logreg
from olist_checkpoint import load_leads
from practice_splits import build_practice_splits

DATA_FOLDER = Path.home() / "Downloads" / "Olist-AIGC5005"
LOGREG_PATH = Path("artifacts/logreg_v2_sk191.pkl")
FEATURE_COLS = ["origin", "landing_page_id", "contact_month", "contact_dayofweek"]


def main() -> None:
    leads, _ = load_leads(DATA_FOLDER)
    splits = build_practice_splits(leads)
    logreg_artifact = load_saved_logreg(LOGREG_PATH)

    for split in splits:
        train_df = _leads_to_dataframe(list(split.training))
        score_df = _leads_to_dataframe(list(split.scoring))

        X_train = train_df[FEATURE_COLS]
        y_train = train_df["signup_30d"]
        X_score = score_df[FEATURE_COLS]
        y_score = score_df["signup_30d"]

        tree_clf = Pipeline(
            steps=[
                ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), FEATURE_COLS)])),
                ("tree", DecisionTreeClassifier(max_depth=3, random_state=42)),
            ]
        )
        tree_clf.fit(X_train, y_train)

        tree_probs = tree_clf.predict_proba(X_score)[:, 1]
        logreg_probs = logreg_artifact.pipeline.predict_proba(X_score)[:, 1]

        tree_auc = roc_auc_score(y_score, tree_probs) if y_score.nunique() > 1 else float("nan")
        logreg_auc = roc_auc_score(y_score, logreg_probs) if y_score.nunique() > 1 else float("nan")

        # Top-100 lead lift/gain comparison on this March split
        top_n = min(100, len(score_df))
        base_rate = y_score.mean()
        tree_top_rate = y_score.iloc[tree_probs.argsort()[::-1][:top_n]].mean()
        logreg_top_rate = y_score.iloc[logreg_probs.argsort()[::-1][:top_n]].mean()

        print(
            f"{split.name} ({split.start}..{split.end}): "
            f"n_score={len(score_df)}, base_rate={base_rate:.4f} | "
            f"LogReg AUC={logreg_auc:.4f}, top{top_n}_rate={logreg_top_rate:.4f} | "
            f"Tree(d=3) AUC={tree_auc:.4f}, top{top_n}_rate={tree_top_rate:.4f}"
        )


if __name__ == "__main__":
    main()
