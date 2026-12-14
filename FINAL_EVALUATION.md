# Final Evaluation Preparation

## Purpose

This module prepares and validates the historical training

population and reserved May 2018 test population for the

Anutio lead prioritization project.

Preparation is separate from final model selection,

training and performance evaluation.

## Reproduction

Activate the shared aigc5005-leads Conda environment.

Run:

```bash

python -B final_evaluation.py "/path/to/olist/data"

```

This command verifies population counts, historical training

integrity, chronological boundaries and review capacity.

It does not select or train a final model and does not

evaluate May performance.

## Verified Historical Training Population

| Property | Value |

|---|---|

| Decision date | 2018-05-01 |

| Earliest contact | 2017-06-14 |

| Latest contact | 2018-03-31 |

| Eligible training leads | 5344 |

| Positive outcomes | 314 |

| Negative outcomes | 5030 |

| Positive outcome rate | 5.88% |

### Training Fingerprint

SHA-256:

9ed591393a2b45d2bc57c81493347a554f36c6ba15405cad3316b50ed5ed94ce

The fingerprint uses the same deterministic serialization

and ordering as the shared practice split implementation.

Unexpected historical counts or fingerprint changes cause

population verification to fail.

## Temporal Leakage Prevention

Only historical leads whose complete 30-day outcome

windows ended strictly before May 1, 2018, are eligible

for final training.

March 31 is the latest eligible contact date.

April contacts are excluded because their complete

outcome windows were not mature before the decision date.

May contacts are reserved for final evaluation.

The module also validates:

- Nonempty training and scoring populations.

- Unique lead identifiers.

- Nonblank lead identifiers.

- Non-overlapping training and scoring populations.

- Both binary outcome classes in historical training.

- Reserved scoring date boundaries.

## Reserved Final-Test Population

| Property | Value |

|---|---:|

| Incoming leads | 1303 |

| Complete batches | 13 |

| Leads in partial batch | 3 |

| Review slots per complete batch | 20 |

| Partial-batch review slots | 0 |

| Total review slots | 260 |

The proposed partial-batch policy rounds review capacity

down to the nearest integer.

The team has approved this partial-batch policy.

## Business Success Criterion

The selected model must capture at least two additional

recorded 30-day signups per 100 incoming leads compared

with the frozen strongest simple rule.

For 1303 incoming leads, the minimum integer improvement

is 27 additional captured signups.

The required improvement is calculated without inspecting

reserved May outcomes.

The final success criterion must be assessed using actual

reserved test results after team authorization.

## Frozen selection

The team approved logistic regression and the landing-page rule in [MODEL_SELECTION.md](MODEL_SELECTION.md) before May evaluation. That record remains unchanged.

## Automated Verification

The final evaluation preparation module contributes

59 automated tests.

The tests cover:

- Chronological training and scoring boundaries.

- Historical outcome maturity.

- Population overlap and duplicate identifiers.

- Invalid historical labels.

- Deterministic population ordering.

- Historical training fingerprint integrity.

- Review capacity calculations.

- Required improvement calculations.

- Preparation summary privacy.

- Independence from reserved May outcome values.

- Rejection of unexpected population counts.

## Historical preparation test results

| Verification | Result |

|---|---|

| Final preparation tests | 59 passed |

| Complete repository tests | 251 passed |

| Additional subtests | 10 passed |

| Repository-wide Ruff checks | Passed |

| Historical training fingerprint | Matched |

| Reserved population verification | Passed |

| Review capacity verification | Passed |

| Repeated preparation output | Byte-for-byte identical |

Verification was performed using Python 3.11.18 in the

shared Windows Conda environment.

## Data Privacy

Preparation output contains aggregate metadata and the

historical training fingerprint.

Raw lead identifiers, reserved outcome counts and final

performance metrics are not exported.

Raw datasets and private row manifests remain outside Git.

## Outcome-Free Final Scoring

Both the model and simple rule receive immutable intake-only records without the signup_30d field. Both review selections are frozen before reserved outcomes are accessed and joined for evaluation.

Synthetic tests verify outcome-free scoring, delayed outcome access, selection independence from outcomes, and rejection of incomplete scores.

## Limitations

The existing dataset loader constructs outcome labels

internally, including labels for reserved May contacts.

The preparation module does not report or evaluate those

reserved outcomes. Scoring callbacks receive outcome-free records, but physical isolation of labels at the dataset loader level has not been implemented.

The separate `run_final_evaluation.py` implements the authorized one-time evaluation with an exclusive external lock and refusal to overwrite existing results.

The reserved population is checked by count, uniqueness

and chronological boundaries, but a separate outcome-free

fingerprint of the reserved population is not yet recorded.

The historical evaluation measures retrospective capture

of recorded signups rather than causal conversion gains.

## Final evaluation status: completed once

| Metric | Logistic regression | Landing-page rule |
|---|---:|---:|
| Incoming leads | 1303 | 1303 |
| Review slots | 260 | 260 |
| Available signups | 92 | 92 |
| Captured signups | 43 | 35 |
| Precision | 0.1654 | 0.1346 |
| Recall | 0.4674 | 0.3804 |
| Lift | 2.3423 | 1.9066 |
| Signups per 100 | 3.3001 | 2.6861 |

Improvement: 8 captures, 0.6140 per 100, or 22.86% relative to the rule. The required improvement was 27 captures; the target was not met. These are retrospective captures, not causal conversion gains.

- Results: [reports/final.json](reports/final.json)
- Model: `registry/logreg-final-v1/model.pkl`
- Metadata: `registry/logreg-final-v1/model.metadata.json`
- Selection commit: `61648a3f9e4d2c535a71670114ff50c7a51749d8`
- Runner commit: `d616fdf0e62f95bed8fff33637a36ffe39594fec`
- Published results commit: `c9704cee8abce8ab852d2b9ad49eaf57108ef09d`
- Model SHA-256: `4c391ce7666bb2dc83219e5e3fbc5b27a81471baba30077bb1eda47523cb8487`

The original execution used Python 3.11.18 and scikit-learn 1.9.1. The approved logistic regression uses max_iter=1000 and random_state=42, with categorical one-hot encoding and numeric month and weekday. The rule uses a minimum of 20 historical observations per group and overall-rate fallback. Full provenance is in final.json and the frozen selection record. The exact execution timestamp was not recorded in final.json.

Do not rerun May or delete the execution lock. Reproduction should verify the preserved results and train only on eligible historical data, without evaluating May outcomes again. All three original artifacts were compared byte-for-byte against external backups after March reporting. The integrated repository subsequently passed 279 tests, 10 subtests and Ruff.

## Contributor

Vedant Sharma

Generative AI assistance: ChatGPT assisted with preparation

code, automated test design and documentation. The

contributor executed the verification commands and

reviewed the resulting output.
