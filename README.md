---
title: Anutio Lead Prioritization
emoji: 📇
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Which incoming leads should sales review first?
---

# Which incoming leads should sales review first?

AIGC 5005 Final Project: a capstone feasibility prototype for Anutio, by AAAi Solutions.

If a salesperson can review only 20 of every 100 incoming leads, can a model pick 20 that
hold at least two more recorded 30-day signups than the best simple rule? We test this on
public Olist marketing-funnel data, used as a stand-in for Anutio's own leads.

- **Live app (Hugging Face Space):** https://huggingface.co/spaces/bibhashdas/anutio-lead-prioritization
- **Demonstration video:** [Watch the five-person team demo (8:33)](https://drive.google.com/file/d/1qMXHPaQi1CqcZIlUQJrpmmRPMBZbRrfL/view?usp=sharing)
- **Documents:** [SCOPE.md](SCOPE.md) · [DATA.md](DATA.md) · [REPORT.md](REPORT.md) · [HANDOFF.md](HANDOFF.md)

## Team

| Member | GitHub | Parts owned |
|---|---|---|
| Sahar | [@sahar1eshraghi-hash](https://github.com/sahar1eshraghi-hash) | Scope, data loader and 30-day label, source and landing-page rules, data card, report |
| Vedant | [@vedantaxe](https://github.com/vedantaxe) | Practice periods and May hold-out, scoring every method on the same leads, results table, final May test |
| Joe | [@joeflaminio](https://github.com/joeflaminio) | Logistic regression and decision tree, saving the chosen model version |
| Sonam | [@SonamTsheringHumber](https://github.com/SonamTsheringHumber) | Shared environment and settings, PyTorch model, error analysis, fresh-clone check |
| Bibhash | [@bibhash2oct-gif](https://github.com/bibhash2oct-gif) | Gradio app, input checks, Hugging Face Space, README |

## 1. Install

You need [conda](https://docs.conda.io/) and Git. From a terminal:

```bash
git clone https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization.git
cd aigc5005-anutio-lead-prioritization
conda env create -f environment.yml
conda activate aigc5005-leads
```

## 2. Get the data (one manual step)

The data is not stored in this repository.

1. Sign in to Kaggle and open the
   [Marketing Funnel by Olist](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist) page.
2. Click **Download** and unzip it into a folder **outside** this repository,
   for example `~/Downloads/Olist-AIGC5005` (Mac) or `C:\Users\you\Downloads\Olist-AIGC5005` (Windows).
3. Check that the folder holds `olist_marketing_qualified_leads_dataset.csv` and
   `olist_closed_deals_dataset.csv`.
4. Check the counts:

```bash
python -B olist_checkpoint.py ~/Downloads/Olist-AIGC5005
```

Expected: 8,000 intake leads, 842 matched deals, 7,158 unmatched, 1 excluded, 7,999 usable
leads and 554 recorded signups within 30 days.

## 3. Run the checks

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

## 4. Train and compare

All settings (seed, 30-day window, 20 review spots per 100 leads, May hold-out, model
settings) are in [configs/base.yaml](configs/base.yaml). Run these in order. None of them
looks at May 2018 results.

```bash
# a. Four March practice folds; training rows only from leads whose 30 days had ended (Vedant)
python -B practice_splits.py ~/Downloads/Olist-AIGC5005

# b. Simple rules on the same folds: random, lead source, landing page (Vedant)
python -B baselines.py ~/Downloads/Olist-AIGC5005

# c. Models on the same folds and review spots, including PyTorch (Vedant, Sonam)
python -B candidate_comparison.py ~/Downloads/Olist-AIGC5005

# d. PyTorch error analysis on the March folds (Sonam)
python -B pytorch_error_report.py ~/Downloads/Olist-AIGC5005 --reports reports

# e. Logistic regression (Joe)
python -B logreg_model.py ~/Downloads/Olist-AIGC5005 --out artifacts/logreg_v2.pkl

# f. Check the May test population; prints counts only, no May results (Vedant)
python -B final_evaluation.py ~/Downloads/Olist-AIGC5005

# g. PyTorch model for the May decision; learns only from leads whose 30 days ended before May 1 (Sonam)
python -B pytorch_model.py ~/Downloads/Olist-AIGC5005 --final-model --save registry/pytorch-may-decision

# h. Compare all six methods on the March folds with the same 20-per-100 review limit
python -B practice_reporting.py ~/Downloads/Olist-AIGC5005
```

More detail: [BASELINES.md](BASELINES.md), [CANDIDATE_COMPARISON.md](CANDIDATE_COMPARISON.md),
[FINAL_EVALUATION.md](FINAL_EVALUATION.md) and [MODEL_SELECTION.md](MODEL_SELECTION.md).

### The May test (run once, do not run again)

Before looking at May, the team chose logistic regression and named the landing-page rule as
the rule to beat ([MODEL_SELECTION.md](MODEL_SELECTION.md)). Vedant ran the May test once with
`run_final_evaluation.py`. The result is in [reports/final.json](reports/final.json) and the
model it trained is `registry/logreg-final-v1`. The script refuses to run a second time.

| May 2018: 1,303 leads, 260 review spots, 92 signups | Signups found |
|---|---|
| Logistic regression | 43 |
| Landing-page rule | 35 |

Logistic regression found 8 more signups, or 0.61 more per 100 leads. The target was 2 more
per 100, so the target was not met. More detail: [FINAL_EVALUATION.md](FINAL_EVALUATION.md).

### Rebuild with one command

```bash
python -B make_all.py ~/Downloads/Olist-AIGC5005
```

It first checks that the saved May result and final model are unchanged. It then rebuilds the
March reports and trains a new model version in `registry/logreg-reproduction-<time>/`, with
the reports inside that folder. It never scores May again.

## 5. Start the app

```bash
python app.py
```

Open the address it prints (http://127.0.0.1:7860). The start line names the model in use.

**Model in use now:** the final logistic regression, `registry/logreg-final-v1`. It learned
from 5,344 Olist leads whose 30 days ended before May 1, 2018, and it is the model tested once
on May. The app shows the chance of a recorded signup within 30 days and compares it with the
6.9% average lead. Joe's earlier demo model, trained on synthetic leads, is still in
`artifacts/logreg_checkpoint_v1.pkl`. Set `MODEL_VERSION` to that file to show it.

The app reads its settings from the `app:` section of `configs/base.yaml`. Two environment
variables override them, so the team can switch models without changing code:

| Variable | Meaning | Example |
|---|---|---|
| `MODEL_KIND` | `sklearn` or `pytorch` | `pytorch` |
| `MODEL_VERSION` | Saved model the app loads | `registry/pytorch-v1` |

```bash
# Mac or Linux
MODEL_KIND=pytorch MODEL_VERSION=registry/pytorch-v1 python app.py
```

```powershell
# Windows PowerShell
$env:MODEL_KIND = "pytorch"; $env:MODEL_VERSION = "registry/pytorch-v1"; python app.py
```

On the Hugging Face Space, set the same two names under **Settings → Variables and secrets →
New variable**, then restart the Space.

The app checks the date (YYYY-MM-DD), the lead source (from the list) and the landing page
ID (32 letters and numbers, or blank). Bad input gets a plain message, not an error. A missing
or changed model file stops the app at start with a one-line message. Each model version
needs a recorded SHA-256 checksum. Keep `<model-name>.metadata.json` beside a scikit-learn
pickle, or use `metadata.json` in a dedicated version folder. PyTorch uses `metadata.json`
beside `model.pt`. Set `model_sha256` to the digest of the file saved for that version.

## Repository layout

| Path | What it holds |
|---|---|
| `app.py` | Gradio app (Bibhash) |
| `olist_checkpoint.py` | Data loader, 30-day label, source and landing-page rules (Sahar) |
| `practice_splits.py`, `baselines.py`, `evaluation.py` | Practice folds, simple rules, shared ranking and scoring (Vedant) |
| `candidate_comparison.py`, `practice_reporting.py`, `final_evaluation.py` | Model comparison, March reports and May test preparation (Vedant) |
| `run_final_evaluation.py`, `make_all.py` | The one-time May test and the one-command rebuild (Vedant) |
| `logreg_model.py`, `tree_march_benchmark.py`, `artifacts/` | Logistic regression, decision tree and saved checkpoints (Joe) |
| `pytorch_model.py`, `error_analysis.py`, `pytorch_error_report.py` | PyTorch model and error analysis (Sonam) |
| `configs/base.yaml` | All settings |
| `registry/` | Saved model versions with metadata and file hashes; the app uses `registry/logreg-final-v1` |
| `reports/` | Results tables and the final test |
| `test_*.py` | Tests |
| `environment.yml`, `requirements*.txt`, `pyproject.toml` | Environment, pinned packages, ruff and pytest settings |

## Data licence and credit

Olist published the data under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). We credit Olist, use it
for this noncommercial course project, and share adapted data under the same licence. No
Anutio data, internal documents or credentials are in this repository or the Space.

## AI assistance

OpenAI Codex helped draft the data loader, rules, tests and handoff. Claude (Anthropic)
helped suggest datasets, draft `app.py`, `test_app.py` and this README, plan the Hugging Face
Space, and check that the saved models load in the app. Each owner
reviewed their part and can explain it.
