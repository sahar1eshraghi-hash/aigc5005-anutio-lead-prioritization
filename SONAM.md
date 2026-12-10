# Sonam: environment, PyTorch model, error analysis, fresh-clone check

## Set up the shared environment (everyone)

```powershell
conda env create -f environment.yml
conda activate aigc5005-leads
python -B olist_checkpoint.py "C:\path\to\Olist-AIGC5005"   # 8,000 / 842 / 7,158 / 1 / 7,999 / 554
python -m pytest
```

Settings (seed, window, 20 spots per 100, May cut-off, PyTorch settings) live in `configs/base.yaml`.

## First PyTorch practice run

```powershell
python -B pytorch_model.py "C:\path\to\Olist-AIGC5005" --as-of 2018-04-01 --save registry\pytorch-v1
```

- Inputs: `origin`, `landing_page_id`, weekday of `first_contact_date`. No IDs, no closed-deal fields.
- Trains only on leads whose 30-day window ended before `--as-of` (same rule as Sahar's baselines).
- Landing pages with fewer than 20 eligible leads share one `<rare>` embedding; blank source is `<missing>`; literal `unknown` stays its own category.
- Refuses any run that would touch May 2018.
- `pick_top` is a placeholder for batching. Once Vedant's practice split and scorer are merged, score through his code instead so every method uses the same batches and tie-breaker.
- `TorchLeadModel.load(folder).score_one(date, origin, page)` scores one lead for Bibhash's app. A missing model raises `FileNotFoundError`; a bad date raises `ValueError`.

## Error analysis (practice periods only, never May)

```python
from error_analysis import worst_predictions, segment_table, write_csv
worst = worst_predictions(scoring_rows, scores, n=10)        # 10 missed signups + 10 false alarms
write_csv(segment_table(scoring_rows, picked, "origin"), Path("reports/errors_by_origin.csv"))
```

## Fresh-clone check (before submission)

`powershell -ExecutionPolicy Bypass -File fresh_clone_check.ps1 -Branch main -DataDir "C:\path\to\Olist-AIGC5005"`
