

\# Chronological Practice Baseline Evaluation



\## Purpose



This evaluation establishes reproducible reference performance

for the Anutio lead prioritization project using the real Olist

marketing funnel dataset.



The objective is to identify the strongest simple historical

rule against which candidate machine learning models will

be compared.



\## Reproduction



Activate the project environment and execute:



```bash

python -B baselines.py "/path/to/olist/data"

```



The data directory must contain:



\- olist\_marketing\_qualified\_leads\_dataset.csv

\- olist\_closed\_deals\_dataset.csv



Raw data and generated row-level manifests remain outside Git.



\## Evaluation Protocol



\- Four chronological practice folds during March 2018.

\- Historical training outcomes must be strictly more than

&#x20; 30 days old at the beginning of each scoring period.

\- Training and scoring populations must not overlap.

\- All baselines use identical chronological scoring batches.

\- Leads are ordered by first contact date and lead ID.

\- Each complete batch contains 100 incoming leads.

\- Each complete batch receives 20 review slots.

\- Partial-batch review capacity is rounded down.

\- Ranking ties are resolved by ascending lead ID.

\- Aggregate metrics are calculated using pooled counts.



The partial-batch rounding convention remains subject to

team confirmation.



\## Practice Population



| Fold | Training | Scoring | Reviews | Available signups |

|---|---:|---:|---:|---:|

| March 1-7 | 3036 | 250 | 50 | 23 |

| March 8-14 | 3306 | 298 | 59 | 27 |

| March 15-21 | 3562 | 265 | 53 | 31 |

| March 22-31 | 3788 | 360 | 72 | 33 |

| Total | Not additive | 1173 | 234 | 114 |



Historical training populations overlap across folds and

therefore must not be summed.



\## Baseline Definitions



\### Random



Deterministic pseudorandom ranking independent of outcomes.



The four chronological folds use seeds 5005, 5006,

5007 and 5008 respectively.



\### Source



Ranks leads by the historical recorded 30-day signup rate

associated with their acquisition source.



\### Landing Page



Ranks leads by the historical recorded 30-day signup rate

associated with their landing page.



Both historical rules reuse the existing checkpoint

implementation. Groups with fewer than 20 eligible

historical observations, including unseen groups, receive

the overall eligible historical signup rate.



\## Results by Fold



| Fold | Random | Source | Landing page |

|---|---:|---:|---:|

| March 1-7 | 4 | 6 | 9 |

| March 8-14 | 4 | 8 | 9 |

| March 15-21 | 5 | 8 | 10 |

| March 22-31 | 8 | 12 | 10 |

| Total captured signups | 21 | 34 | 38 |



\## Aggregated Practice Results



| Metric | Random | Source | Landing page |

|---|---:|---:|---:|

| Incoming leads | 1173 | 1173 | 1173 |

| Reviewed leads | 234 | 234 | 234 |

| Available signups | 114 | 114 | 114 |

| Captured signups | 21 | 34 | 38 |

| Precision | 0.0897 | 0.1453 | 0.1624 |

| Recall | 0.1842 | 0.2982 | 0.3333 |

| Lift | 0.9234 | 1.4951 | 1.6709 |

| Signups per 100 | 1.7903 | 2.8986 | 3.2396 |

| Gain over random per 100 | 0.0000 | 1.1083 | 1.4493 |



\## Strongest Simple Rule



The landing-page rule is the strongest simple rule under

the current practice evaluation protocol.



It captures 38 recorded signups compared with 34 for

source and 21 for random selection.



The source rule is preferred if both simple rules achieve

identical aggregate practice performance.



\## Candidate Model Success Target



The project target is at least two additional recorded

signups per 100 incoming leads relative to the selected

strongest simple rule.



On the March practice population, a candidate would need

to capture at least 62 recorded signups to meet this

illustrative practice target.



The final May target will depend on the selected baseline's

performance on the reserved May population.



\## Verification



\- 24 practice split tests passed.

\- 49 shared evaluation tests passed.

\- 36 baseline tests passed.

\- Full repository: 145 tests and 10 subtests passed.

\- Complete repository Ruff checks passed.

\- Two independent real-data baseline executions produced

&#x20; byte-for-byte identical output.



\## Limitations



These results describe retrospective ranking performance

on recorded Olist outcomes.



They do not establish that prioritization causes additional

customer signups.



The random baseline represents one deterministic seeded

realization per fold rather than a distribution across

multiple random trials.



Practice performance is not final held-out performance.



The May population remains reserved for final evaluation

after candidate model and baseline selection are frozen.



\## Implementation



\- practice\_splits.py

\- test\_practice\_splits.py

\- evaluation.py

\- test\_evaluation.py

\- baselines.py

\- test\_baselines.py



Contributor: Vedant Sharma



Generative AI assistance: ChatGPT was used to assist with

implementation, test design, debugging and documentation.

The contributor executed the verification commands and

reviewed the generated evaluation results.



