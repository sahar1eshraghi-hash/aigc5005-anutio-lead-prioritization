# Shared Candidate Model Comparison

## Protocol

Four chronological March 2018 folds use only historical outcomes whose 30-day windows ended strictly before each fold starts. Scoring outcomes are masked for candidate callbacks. All methods use identical chronological batches, 20 review slots per 100 leads, floor rounding for partial batches and ascending lead ID for score ties. March outcomes mature before May 1. No May performance is evaluated by the practice reporting command.

## Reproduction

```bash
python -B practice_reporting.py "/path/to/olist/data"
```

Outputs: `reports/results.csv` (30 records), `reports/fold_summary.csv` (6 records), and `reports/run_log.csv` (24 records). The log describes the latest complete reporting run, not every historical experiment. The committed run identifies source commit `6c8e0049fbd793fbaeb9980369dfe878b4516394`; the later lint-only correction does not alter calculations.

## Methods

Random uses seeds 5005–5008; source and landing-page rules use historical rates with minimum group size 20 and overall-rate fallback. Logistic regression reuses Joe's production scorer (max_iter=1000, random_state=42, categorical origin/page, numeric month/weekday, scores rounded to six decimals). The tree uses depth 3, random_state=42 and one-hot encoding of all four features. PyTorch uses Sonam's model: seed 5005, minimum page observations 20, embedding dimension 4, hidden size 8, 300 epochs, learning rate 0.01 and weight decay 0.001. Each candidate is trained independently per fold.

## Populations and captures

| Fold | Training | Incoming | Reviews | Available | Random | Source | Page | Logistic | Tree | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Mar 1–7 | 3036 | 250 | 50 | 23 | 4 | 6 | 9 | 8 | 8 | 8 |
| Mar 8–14 | 3306 | 298 | 59 | 27 | 4 | 8 | 9 | 13 | 2 | 12 |
| Mar 15–21 | 3562 | 265 | 53 | 31 | 5 | 8 | 10 | 9 | 6 | 9 |
| Mar 22–31 | 3788 | 360 | 72 | 33 | 8 | 12 | 10 | 16 | 7 | 14 |
| Pooled | Not additive | 1173 | 234 | 114 | 21 | 34 | 38 | 46 | 23 | 43 |

Training fingerprints are recorded in `reports/run_log.csv`.

## Pooled metrics and fold spread

| Method | Precision | Recall | Lift | Pooled rate | Gain vs page | Fold mean | Sample SD | Min | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | .0897 | .1842 | .9234 | 1.7903 | -1.4493 | 1.7628 | .3785 | 1.3423 | 2.2222 |
| Source | .1453 | .2982 | 1.4951 | 2.8986 | -.3410 | 2.8592 | .4048 | 2.4000 | 3.3333 |
| Landing page | .1624 | .3333 | 1.6709 | 3.2396 | 0 | 3.2929 | .4709 | 2.7778 | 3.7736 |
| Logistic | .1966 | .4035 | 2.0227 | 3.9216 | .6820 | 3.8508 | .6440 | 3.2000 | 4.4444 |
| Tree | .0983 | .2018 | 1.0114 | 1.9608 | -1.2788 | 2.0199 | 1.0452 | .6711 | 3.2000 |
| PyTorch | .1838 | .3772 | 1.8908 | 3.6658 | .4263 | 3.6280 | .3933 | 3.2000 | 4.0268 |

Rates and gains are captures per 100 incoming leads. Pooled rates use pooled counts; fold means and sample standard deviations weight each of the four folds equally. Spread is descriptive, not a confidence interval.

## Interpretation and selection

Landing page is the strongest simple rule. Logistic regression captures eight more signups (+21.05%, +0.6820 per 100), wins against the rule in two of four folds, and beats or ties PyTorch in all four. PyTorch has lower fold variability than logistic regression. No method meets the practice target of 24 additional captures (62 total). The team froze logistic regression and landing page before May; see [MODEL_SELECTION.md](MODEL_SELECTION.md). The subsequent one-time May evaluation is documented separately in [FINAL_EVALUATION.md](FINAL_EVALUATION.md).

## Verification and limitations

All six capture counts reproduced in the Windows Conda environment; 279 tests and 10 subtests passed, and Ruff passed after a lint-only correction. Cross-platform bitwise reproducibility is not established. Four folds provide limited evidence of stability; retrospective capture does not establish causal conversion improvement. Raw data and individual lead IDs are not exported by the reporting module.

## Contributors and AI assistance

Vedant Sharma: shared evaluation, integration, reporting, testing and documentation. Joe: logistic regression and tree. Sonam: PyTorch. Sahar: data loader and historical rules. ChatGPT assisted Vedant with code, tests, debugging, Git commands and documentation; Vedant executed the checks and reviewed the results.
