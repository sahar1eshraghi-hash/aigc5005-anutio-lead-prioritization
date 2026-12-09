# Sahar’s AIGC 5005 checkpoint handoff

AAAi Solutions is testing whether a model can capture at least two more recorded 30-day seller signups than the strongest simple rule, on average, using the same 20 review spots per 100 incoming leads. Olist supplies public practice data. Anutio’s qualification criteria and weekly capacity still need sponsor confirmation.

## Reproduce the data check

Use Python 3.11 or later. These files use the standard library. From the folder containing `olist_checkpoint.py`, point the loader at the folder containing both official CSVs. On Sahar’s Windows laptop the commands are:

```powershell
python -B olist_checkpoint.py "$env:USERPROFILE\Downloads\Olist-AIGC5005"
python -B -m unittest -v
```

Other teammates can use their own data folder. The first command prints the counts. To save a local table, add `--export` followed by a new CSV path outside Git. The loader refuses to overwrite a file. Keep the raw and labelled CSVs outside the repository.

| Check on the official files | Verified count |
|---|---:|
| Incoming lead IDs | 8,000 |
| Lead IDs matched to a recorded deal | 842 |
| Leads without a matching deal | 7,158 |
| Wins dated before first contact, excluded | 1 |
| Usable lead rows | 7,999 |
| Recorded signups within 0–30 days | 554 |

We start with all incoming leads and match by `mql_id`. Each file has unique lead IDs. A signup on the first-contact date or the 30th calendar day counts. A later win or an unmatched lead gets 0 for this specific window. The files do not establish the ultimate status of unmatched leads or when tracking ended for each lead.

## Use the right columns

| Column in the local labelled table | Role |
|---|---|
| `mql_id` | Match and align rows. Keep out of model inputs and the demo. |
| `first_contact_date` | Order rows by time. Calendar features may use this date. |
| `landing_page_id` | Intake feature identifying the page on which the lead arrived. |
| `origin` | Intake feature describing where the lead came from. A blank is missing. The literal source category `unknown` is preserved. |
| `signup_30d` | Outcome used for learning from eligible older rows and for evaluation. Keep out of model inputs. |

The first three intake rows have date/source pairs 2018-02-01/social, 2017-10-20/paid_search and 2018-03-22/organic_search. File order is not chronological. Staff IDs, seller IDs and other closed-deal attributes stay out of the labelled table.

## Who owns each handoff

| Owner | By checkpoint | By final delivery |
|---|---|---|
| Sahar | Provide the scope, labelled leads, verified counts and source-based rule to Vedant. | Finish the data card and label tests, hand off the tested landing-page rule and explain what the results mean for Anutio. |
| Vedant | Set aside May 2018, define the practice periods and score random selection and the source rule on the same leads. | Score all candidates, record the team’s choices and run the May final test once. Report the extra recorded signups per 100 incoming leads. |
| Joe | Train and save logistic regression. Give Bibhash a working function that scores one lead. | Compare logistic regression with a shallow decision tree. Save the selected model and its version, and verify that the app loads it. |
| Sonam | Set up the shared environment. Reproduce the counts and checkpoint tests above and check that Joe’s first model runs on a second laptop. | Build the PyTorch model, lead the error analysis and check the project from a fresh clone. Each owner fixes issues in their part. |
| Bibhash | Build the Gradio app with an example input, then connect Joe’s scoring function. | Finish input checks and deployment, assemble each owner’s report section and coordinate the demo. Use a public Hugging Face Space if available, or document the local app check. |

For Bibhash’s demo, the first real intake example uses `2018-02-01`, source `social` and landing page `88740e65d5d6b056e0cda098e1ea6313`. The output describes review priority for a recorded Olist signup within 30 days. Keep lead, seller and staff IDs off screen.

## Practice scoring and the May final test

1. **Before practice.** Vedant reserves all May first contacts. Every method gets the same 20 review spots per 100 incoming leads. Use the same batches and tie-breaker for every method. Joe and Sonam use the same practice splits and fit their data preparation on eligible training rows only.
2. **During practice.** For each scoring period, use only earlier leads whose entire 30-day window finished before the scoring date. A January 1 lead first qualifies as history on February 1. Apply this timing rule to the outcomes used to compare candidates as well. All choices for May must use information available before May 1.
3. **After practice.** All five review Vedant’s results and choose the stronger of Sahar’s source and landing-page rules and one model from logistic regression, the shallow decision tree and PyTorch. Random selection is a reference. If models perform about equally well, choose the simpler one. Record the choices and reasons before opening May outcomes.
4. **Final test.** Vedant runs the frozen rule and model once on the same May leads, records their picks and then checks the outcomes. Report both signup counts and the extra signups per 100 incoming leads. For equal batches of 100, a rule finding 3 and a model finding 5 gives a gain of 2. The target is an average gain of at least 2. Report whether gains repeat across periods. Recommend the simple rule if the model cannot consistently beat it.

### Using Sahar’s source and landing-page rules

Vedant can call `load_leads(data_folder)` with a Python `Path` to get the labelled rows and audit. Both rules return scores. Vedant’s evaluation code uses those scores to fill the review spots.

```python
from olist_checkpoint import landing_page_rule, source_rule

# Vedant supplies the historical rows, scoring rows and first scoring date.
source = source_rule(practice_history, as_of=scoring_start)
page = landing_page_rule(practice_history, as_of=scoring_start)
source_scores = {row.mql_id: source.score(row.origin) for row in scoring_rows}
page_scores = {row.mql_id: page.score(row.landing_page_id) for row in scoring_rows}
```

Use a source or landing page’s own rate once it has at least **20 eligible earlier leads**. With 19 or fewer, or a blank or unseen value, use the overall signup rate across all eligible earlier leads. At exactly 20, use the group’s recorded signups divided by 20, even if the result is zero. Both counts and rates use only leads whose 30th day ended before scoring. The separate review budget remains 20 picks per 100 incoming leads.

Each person tests their code, writes their report section, speaks in the demo and makes at least five meaningful commits from their own account by final delivery. Another teammate reviews each change before it merges.

## Source and assistance

Olist published the [Marketing Funnel by Olist dataset](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist) under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The local derived table joins the two files, removes one invalid chronology, and adds a 30-day label. Credit Olist, keep the work noncommercial and apply the same licence when sharing adapted data. For the course AI-assistance disclosure, record that OpenAI Codex assisted with drafting the loader, baseline, tests and handoff. Each owner should review and be able to explain their part.
