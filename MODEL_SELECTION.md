

# Final Model Selection Record

## Decision Status

On December 13, 2026, Sahar accepted Vedant’s recommendation to test logistic regression against the landing-page rule. Vedant owns the one-time May evaluation.

## Project Objective

Capture at least two additional recorded 30-day signups

per 100 incoming leads compared with the strongest simple

rule under the same review capacity.

## Shared Practice Evaluation

- Practice period: March 1-31, 2018.

- Chronological practice folds: 4.

- Incoming leads: 1173.

- Review slots: 234.

- Available recorded signups: 114.

- Partial-batch capacity: floor, approved by the team.

- Ranking tie-breaker: ascending lead ID.

## Current Practice Results

| Method | Captured signups | Gain per 100 vs strongest rule |
|---|---:|---:|
| Random | 21 | -1.4493 |
| Source | 34 | -0.3410 |
| Landing page | 38 | 0.0000 |
| PyTorch | 43 | 0.4263 |
| Logistic regression | 46 | 0.6820 |
| Decision tree | 23 | -1.2788 |

Vedant confirmed the combined six-method table. Each method used the same 234 review spots across 1,173 March leads.

## Final Decision

- **Selected model.** Use logistic regression. Fit it on the 5,344 eligible historical leads listed below, with May 1, 2018 as the training cutoff. Use the same single-lead scoring function used in March. [Model implementation at the selected commit](https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization/blob/8add24cdbef0352d69c545896e3a4f23cda8173d/logreg_model.py)
- **Model settings.** Use scikit-learn 1.9.1 with `LogisticRegression(max_iter=1000, random_state=42)` and the library defaults for other parameters. One-hot encode lead source and landing page, ignore unseen categories, and use contact month and weekday as numeric inputs.
- **Selected rule.** Use the landing page’s recorded signup rate when at least 20 eligible historical leads came through that page. Otherwise use the overall rate from the same training population. [Rule implementation at the selected commit](https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization/blob/dbf8045b64fbbd1a45a10aef130396603844433c/olist_checkpoint.py)
- **Reason for the choice.** Logistic regression captured the most March signups among the models. Landing page was the strongest simple rule. The model gained 8 signups, or 0.68 per 100 incoming leads, and beat the rule in two of four folds. The March gain fell below the target of 2 per 100.

## Final Historical Training Population

- Decision date: 2018-05-01.

- Historical contact dates: 2017-06-14 to 2018-03-31.

- Eligible training rows: 5344.

- Recorded positive outcomes: 314.

- Negative outcomes: 5030.

Training SHA-256:

9ed591393a2b45d2bc57c81493347a554f36c6ba15405cad3316b50ed5ed94ce

Only historical leads whose complete 30-day outcome windows

ended strictly before May 1 are eligible.

April contacts are excluded from final training.

## Reserved Final Test

- Start: 2018-05-01.

- End exclusive: 2018-06-01.

- Incoming leads: 1303.

- Review capacity: 260.

- Complete batches: 13.

- Remaining partial batch: 3 leads.

- Required improvement: at least 27 captured signups.

Review capacity follows the team-approved floor policy.

## Final Execution Requirements

Before evaluating May:

1. Complete all required candidate practice comparisons.

2. Confirm the shared evaluation conventions.

3. Select and document the final candidate.

4. Freeze the strongest simple rule.

5. Freeze model settings and implementation versions.

6. Verify the historical training fingerprint.

7. Record who made the selection and when, as documented above.

8. Commit the completed selection record.

9. Execute the authorized final evaluation once.

10. Preserve the results without subsequent test-driven tuning.

## Final Test Status

NOT EXECUTED

May results and the final verdict are pending.

## Limitations

The evaluation measures retrospective capture of recorded

signups, not causal changes in customer conversion.

The final success target must be reported as achieved or

not achieved using the actual reserved test results.

## Contributor

Vedant Sharma

Generative AI assistance: ChatGPT assisted with preparation

code, validation design and documentation.
