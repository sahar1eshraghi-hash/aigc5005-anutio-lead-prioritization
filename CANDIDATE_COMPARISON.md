

\# Shared Candidate Model Comparison



\## Purpose



This module compares candidate machine learning models

against reproducible historical baselines using identical

chronological practice populations and review capacity.



The comparison supports the Anutio lead prioritization

project's model selection process.



\## Reproduction



Activate the shared aigc5005-leads environment and run:



```bash

python -B candidate\_comparison.py "/path/to/olist/data"

```



The command uses the shared settings in configs/base.yaml.



No final May performance evaluation is performed.



\## Evaluation Protocol



All candidates use the four chronological March practice

folds defined in practice\_splits.py.



The shared evaluator enforces:



\- Identical incoming lead populations.

\- Identical chronological batch boundaries.

\- Twenty review slots per complete batch of 100 leads.

\- Proportionally reduced partial-batch capacity, rounded down.

\- Descending score ranking.

\- Ascending lead ID as the deterministic ranking tie-breaker.

\- Pooled aggregate performance metrics.



The partial-batch convention remains subject to team

confirmation.



\## Leakage Prevention



Candidate training receives only historical leads whose

complete 30-day outcome windows ended before the scoring

period begins.



The candidate framework validates:



\- Chronological training and scoring boundaries.

\- Historical outcome maturity.

\- Non-overlapping training and scoring populations.

\- Unique lead identifiers.

\- Both outcome classes in training.

\- Compatibility with the shared evaluation configuration.

\- Complete and finite candidate scores.



True scoring outcomes are masked before candidate scoring

functions receive the practice split.



Original scoring outcomes are retained separately for

evaluation.



Masking reduces direct outcome leakage risk but is not a

substitute for reviewing candidate implementations.



Practice outcomes must also mature before May 1, 2018.



\## PyTorch Integration



The comparison reuses Sonam's existing PyTorch model.



The model is retrained independently for each chronological

practice fold using the eligible historical training rows.



The integration uses the existing train and score\_many

interfaces without modifying the model architecture or

training hyperparameters.



The original model's temporary ranking function is bypassed

in favor of the shared evaluation framework.



\## PyTorch Configuration



\- Random seed: 5005

\- Minimum landing-page observations: 20

\- Embedding dimension: 4

\- Hidden layer size: 8

\- Training epochs: 300

\- Learning rate: 0.01

\- Weight decay: 0.001



The automated training smoke tests use two epochs to reduce

test execution time. Actual practice comparisons use 300.



\## Training Fingerprints



All four training fingerprints match the original shared

practice split fingerprints.



\### March fold 1



Training rows: 3036



SHA-256:



8eabf741dda443013e11d2a3b4a576fe46ae0dec4e9f3e458f5c13c36cd0d272



\### March fold 2



Training rows: 3306



SHA-256:



216d5e56151099fc82ec68a47e6ea003ae637876d1459997b4d00c449e4ca3a5



\### March fold 3



Training rows: 3562



SHA-256:



5bd35230032ed65d876a4c99f8742717c1b2fab02ff1196b969e2868c356da99



\### March fold 4



Training rows: 3788



SHA-256:



f704f17d1dbc0141a819a6cb03627921c748e011ae64676117e46f51452dfcdb



\## Captured Signups by Practice Fold



| Fold | Random | Source | Landing page | PyTorch |

|---|---:|---:|---:|---:|

| March 1-7 | 4 | 6 | 9 | 8 |

| March 8-14 | 4 | 8 | 9 | 12 |

| March 15-21 | 5 | 8 | 10 | 9 |

| March 22-31 | 8 | 12 | 10 | 14 |

| Total | 21 | 34 | 38 | 43 |



\## Aggregated Practice Results



| Metric | Random | Source | Landing page | PyTorch |

|---|---:|---:|---:|---:|

| Incoming leads | 1173 | 1173 | 1173 | 1173 |

| Review slots | 234 | 234 | 234 | 234 |

| Available signups | 114 | 114 | 114 | 114 |

| Captured signups | 21 | 34 | 38 | 43 |

| Precision | 0.0897 | 0.1453 | 0.1624 | 0.1838 |

| Recall | 0.1842 | 0.2982 | 0.3333 | 0.3772 |

| Lift | 0.9234 | 1.4951 | 1.6709 | 1.8908 |

| Signups per 100 | 1.7903 | 2.8986 | 3.2396 | 3.6658 |

| Gain over strongest rule | -1.4493 | -0.3410 | 0.0000 | 0.4263 |



\## Interpretation



Landing page is currently the strongest simple rule.



PyTorch captures five additional recorded signups relative

to landing page, representing a 13.16 percent relative

increase in captured signups.



The absolute improvement is 0.4263 additional recorded

signups per 100 incoming leads.



This is below the project success target of at least two

additional recorded signups per 100 incoming leads.



PyTorch outperforms landing page in two of the four folds.



The results demonstrate retrospective ranking performance

rather than a causal increase in customer signups.



\## Verification



\- Candidate comparison tests: 42 passed.

\- Complete repository: 187 tests passed.

\- Additional subtests: 10 passed.

\- Complete repository Ruff checks passed.

\- All four training fingerprints matched.

\- Two independent real-data executions produced

&#x20; byte-for-byte identical reported output.



Reproducibility was verified in the contributor's current

Windows Conda environment. Cross-platform bitwise model

reproducibility has not been established.



\## Remaining Candidates



The following candidate comparisons remain pending:



\- Logistic regression.

\- Shallow decision tree.



The framework supports additional candidate scoring

functions without changing the shared evaluation protocol.



\## Selection Status



No final model has been selected.



The current practice results are provisional until all

required candidates have been compared and the team has

confirmed the evaluation conventions.



May final-test performance has not been evaluated.



\## Contributors



Shared candidate evaluation integration, testing and

documentation: Vedant Sharma.



PyTorch model implementation: Sonam.



Generative AI assistance: ChatGPT assisted with integration

code, automated test design and documentation. The

contributor executed the verification commands and

reviewed the reported results.
