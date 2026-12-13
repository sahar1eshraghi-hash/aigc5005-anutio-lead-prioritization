# Sonam: environment, PyTorch model, error analysis, fresh-clone check

## Set up the shared environment (everyone)

```powershell
conda env create -f environment.yml
conda activate aigc5005-leads
python -B olist_checkpoint.py "C:\path\to\Olist-AIGC5005"   # 8,000 / 842 / 7,158 / 1 / 7,999 / 554
python -m pytest
```

Settings (seed, window, 20 spots per 100, May cut-off, PyTorch settings) live in `configs/base.yaml`.

## Practice runs (never May)

```powershell
python -B pytorch_model.py "C:\path\to\Olist-AIGC5005" --as-of 2018-03-01
```

- Inputs: `origin`, `landing_page_id`, weekday of `first_contact_date`. No IDs, no closed-deal fields.
- Trains only on leads whose 30-day window ended before `--as-of` (same rule as Sahar's baselines).
- Landing pages with fewer than 20 eligible leads share one `<rare>` embedding; blank source is `<missing>`; literal `unknown` stays its own category.
- Refuses any practice month whose 30-day outcomes were still open on May 1, so March 2018 is the last
  allowed month and April cannot be used for model selection. `--save` refuses a folder that already exists.
- Review picks use the shared policy in `evaluation.py` (capacity rounded down: 98 leads get 19 spots).
- `TorchLeadModel.load` checks `model.pt` against `model_sha256` in `metadata.json` before loading.
- `registry/pytorch-v1` is the retrospective April practice model (PyTorch 56 vs source rule 43 signups in April). It is not the May model.

## Model for the May decision

```powershell
python -B pytorch_model.py "C:\path\to\Olist-AIGC5005" --final-model --save registry\pytorch-may-decision
```

Learns only from leads whose full 30 days finished before May 1, 2018 (first contact on or before March 31).
It does not score May; Vedant runs the single final test.

`TorchLeadModel.load(folder).score_one(date, origin, page)` scores one lead for Bibhash's app. A missing model
raises `FileNotFoundError`; a bad date raises `ValueError`.

## Error analysis (practice periods only, never May)

Errors are judged against the actual review picks: a missed signup is a lead we skipped that signed up within
30 days, and a false alarm is a lead we picked with no recorded signup within 30 days.

```python
from error_analysis import segment_table, worst_predictions, write_csv

worst = worst_predictions(scoring_rows, scores, picked, n=10)
write_csv(segment_table(scoring_rows, picked, "origin"), Path("reports/errors_by_origin.csv"))
```

## Fresh-clone check (before submission)

Use a branch that exists on GitHub and has the environment files: `sonam-pytorch` before the merge, the team's
final branch after it. Each run creates its own uniquely named Conda environment and never removes an existing one.

```powershell
powershell -ExecutionPolicy Bypass -File fresh_clone_check.ps1 -Branch sonam-pytorch -DataDir "C:\path\to\Olist-AIGC5005"
```
