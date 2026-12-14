# Anutio Lead Prioritization: technical report

## Summary

**Not feasible as stated.** In the one-time May test, logistic regression captured 43 recorded Olist signups in 260 review spots, compared with 35 for the landing-page rule. That gain of 0.614 signups per 100 incoming leads fell below our target of 2, so we recommend that Anutio start with a simple rule and test it on its own qualified-prospect data.

## Problem and capstone link

Anutio wants to find qualified prospects across several types of organizations. We focus on one decision a salesperson makes once leads come in: which ones deserve a closer look first? A poor ranking can use up the team’s review time and leave a promising organization off the list.

For this prototype, we assume the team can review 20 of every 100 incoming leads. Using Olist’s public marketplace data, we ask whether a model can capture at least two more recorded 30-day seller signups per 100 incoming leads, on average, than the strongest simple rule using the same 20 spots. For the capstone, Anutio’s sales team will need to define a qualified prospect, show where it records that outcome, and confirm how many leads it can review each week. [Project scope](SCOPE.md)

## Data availability and quality

We used Olist’s public data to test a sales decision: **if a team can review only 20 out of every 100 incoming leads, which 20 should it review first?** Olist records merchants who asked about selling on its marketplace. This gives us a way to test the ranking method. Anutio would still need to define what makes a prospect qualified across the organizations it serves. [Official Olist dataset](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist)

We matched **8,000 incoming leads** to **842 recorded deals** by lead ID. One deal was dated two days before first contact, so we excluded that row. Of the **7,999 usable leads**, **554 (6.93%)** had a recorded signup within 30 days, **287** signed up later, and **7,158** had no matching deal. We counted signups from day 0 through day 30, inclusive. The files do not say how long Olist tracked every lead, so an unmatched lead’s eventual outcome is unknown. [Verified data card](DATA.md)

At first contact, we can use the lead’s source, landing page and contact date. Some pages have very little history: **247 of 495 landing pages appeared only once**. To avoid giving a page a perfect score based on a single signup, our simple rules use the overall historical signup rate until a source or page has at least **20 earlier leads** whose 30-day window has finished.

## Approach and why

We used four March practice periods to mirror how a salesperson would rank newly arrived leads. For each period, only earlier leads whose full 30-day signup window had ended were eligible for training. At scoring time, the available information was the first-contact date, lead source, and landing page. We used lead IDs to match records and closed deals to determine the outcome.

To compare methods fairly, each gets the same 20 review spots per 100 incoming leads, rounded down for smaller batches. We count the recorded signups each method captures in those spots.

**Joe — logistic regression and shallow decision tree.** Logistic regression gives us a simple starting point. It combines four details we know when a lead comes in—source, landing page, month and day of the week—into one score. Higher-scoring leads get reviewed first.

The decision tree asks yes-or-no questions about those same details. It gives higher scores to groups of leads that signed up more often in the training data. We included it to test whether combinations like source and landing page help us find more recorded signups in the same 20 review spots per 100 leads.

**Sonam — PyTorch model.** The model ranks leads using three details known at first contact: the lead source, the landing page, and the day of the week. It learns from earlier leads whose 30-day signup window has ended and gives higher scores to new leads whose details resemble patterns associated with recorded signups. We chose PyTorch to build a neural network that can learn how these details work together across different landing pages.

## Baseline and final results

### March practice

Each method selected 234 of the same 1,173 incoming leads for review. The six method columns show how many of the selected leads had a recorded Olist signup within 30 days. [March results by method and period](https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization/blob/b3ef080ea37ea9f93b09d5474b26bf29227fd5a6/reports/results.csv)

| March period | Review spots per method | Random | Source rule | Landing-page rule | Logistic regression | Decision tree | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|
| March 1–7 | 50 | 4 | 6 | 9 | 8 | 8 | 8 |
| March 8–14 | 59 | 4 | 8 | 9 | 13 | 2 | 12 |
| March 15–21 | 53 | 5 | 8 | 10 | 9 | 6 | 9 |
| March 22–31 | 72 | 8 | 12 | 10 | 16 | 7 | 14 |
| **Total** | **234** | **21** | **34** | **38** | **46** | **23** | **43** |

**March practice takeaway.** Logistic regression captured 46 recorded signups and the landing-page rule captured 38. That’s 8 extra signups, or **0.68 extra signups per 100 incoming leads**, below our target of 2 per 100. Logistic regression beat the rule in 2 of the 4 March practice periods.

**Where PyTorch missed signups.** Sonam found two patterns in the March practice results. [PyTorch error analysis](reports/pytorch_practice_errors.json)

- All 43 signups PyTorch captured came from landing pages with at least 20 earlier leads. It missed all 31 recorded signups from rare or previously unseen pages.
- The recorded signup rate rose from 4.3% in the historical data to 9.7% in March. For leads from social channels, it rose from 1.7% to 7.2%. PyTorch selected none of the 139 March social leads and missed all 10 of their recorded signups.

### May results and final verdict

Vedant ran the one-time May test on 1,303 incoming Olist leads. Of these, 92 had a recorded marketplace signup within 30 days. Each method selected 260 leads for review.

| Method | Recorded signups in the 260 review spots | Share of reviewed leads that signed up | Share of all 92 signups captured |
|---|---:|---:|---:|
| Logistic regression | 43 | 16.54% | 46.74% |
| Landing-page rule | 35 | 13.46% | 38.04% |

**Verdict.** Logistic regression captured 8 more signups in the same review spots. That is **0.614 extra signups per 100 incoming leads**, below our target of 2. Meeting the target on this batch required at least 27 extra signups. For Anutio’s capstone, we recommend using the landing-page rule as the starting point and checking whether a model adds enough value on Anutio’s own qualified-prospect data. [Verified May results](https://github.com/sahar1eshraghi-hash/aigc5005-anutio-lead-prioritization/blob/c9704cee8abce8ab852d2b9ad49eaf57108ef09d/reports/final.json)

## Deployment

**How to start it.** Anyone can open the public Gradio app in a browser without signing in. A salesperson enters the first-contact date, lead source and landing page to get a score for one lead. The score helps the team decide which 20 leads to review in a batch of 100. To run it locally from a checkout containing `app.py`, create the environment with `conda env create -f environment.yml`, activate it with `conda activate aigc5005-leads`, then run `python app.py` and open the local address it prints. [Open the Hugging Face Space](https://huggingface.co/spaces/bibhashdas/anutio-lead-prioritization)

**Which version ships.** The live Space runs the final logistic regression model, `logreg-final-v1`. The team video shows Joe’s earlier checkpoint model, trained on synthetic leads. The final model passed both checks on the public Space without signing in. For the example social lead dated `2018-02-01`, it returned a 3.7% chance of a recorded Olist signup within 30 days. Changing the date to `2018-02-30` produced a message explaining that the date does not exist.

The `app` section of `configs/base.yaml` names the model. The `MODEL_KIND` and `MODEL_VERSION` environment variables can override those settings. At startup, the app compares the model file’s SHA-256 checksum with its saved metadata and stops with a message if the file is missing or has changed. An impossible date, an unrecognized source or a malformed page ID also gets a plain-language message.

**What Anutio would need to host it.** A small CPU-only Python service is sufficient for the prototype. For a model trained on Anutio’s own leads, we recommend a private Space or an Anutio server with restricted access. Anutio would need the saved model and its metadata, the package versions in `requirements.txt`, and someone responsible for retraining and checking the model as new outcomes arrive. A connection to Anutio’s CRM could let staff score leads without entering them by hand.

## Technical risks that remain

| Risk | Evidence | Likelihood and impact | What we would do in the first three weeks of the capstone |
|---|---|---|---|
| We could miss prospects that qualify later. | Olist recorded 287 signups after day 30. Another 7,158 leads had no matching deal, and their last follow-up dates are unknown. | Late signups occurred in Olist. The impact at Anutio could be high if its sales cycle is longer. | Ask for dated outcomes and last follow-up dates. Agree on a window with the sales team and check which leads were observed for that long. |
| A source or landing page could look promising by chance. | Of 495 Olist landing pages, 247 appeared only once. | Sparse pages were common. A lucky signup could push a weak lead into a limited review spot. | Count the earlier leads behind each rate. Use the overall rate from Anutio’s eligible history when a group has fewer than 20 leads. Check how often Anutio would need it. |
| Success on Olist may not carry over to Anutio. | Olist records marketplace signups from merchants who already requested contact. Anutio wants to identify qualified prospects across several types of organizations. | The difference in populations is known. Its effect on ranking is untested and could be large. | Ask a sales rep to show examples of qualified prospects and where that decision was recorded. Test the ranking on an approved Anutio sample before relying on it. |

## Plan for the capstone

1. **Week 1 — Define a useful sales outcome.** Agree with Anutio on what makes an organization qualified, when a rep records that decision, how many leads the team can review each week, and what improvement would justify using a model.
2. **Week 2 — Check the data.** Request an approved, de-identified sample with a lead ID, first-contact date, fields available at that moment, qualification outcome and date, and last follow-up date. Check whether the team can reconstruct what it knew when each lead arrived. Keep sponsor records in the agreed private location.
3. **Week 3 — Test a ranked review list.** If the records support a reliable label, build a list for one review batch. Use older leads to set the rule and model, then compare them on newer leads with the same review budget. Count how many qualified prospects each captures. If gains repeat and meet Anutio’s agreed target, propose a small pilot with a rep. If the rule performs just as well, use the rule. If outcomes cannot be measured reliably, improve tracking before testing again.

## Team and sources

| Team member | Project responsibilities | AI assistance |
|---|---|---|
| Sahar | Project scope, data checks, 30-day signup label, source and landing-page rules, data card, and report assembly | OpenAI helped draft code, tests, and project documentation. |
| Vedant | March practice splits, baseline and model comparisons, results table, and the one-time May test | OpenAI ChatGPT helped implement and debug the evaluation code, design tests, and draft documentation. Vedant ran the checks and reviewed the practice results. |
| Joe | Logistic regression, shallow decision tree, and saving the model in a format the app can load | Google Gemini helped with programming commands for the logistic regression model. |
| Sonam | Shared environment, PyTorch model, error analysis, and testing the project from a fresh clone | Anthropic Claude helped with code improvements, debugging, and understanding problems. |
| Bibhash | Gradio app, input checks, Hugging Face deployment, README, and app demo | Anthropic Claude helped suggest datasets and draft `app.py`, `test_app.py`, and the README. |

**Data source and licence.** Olist published the marketing leads and closed deals used in this noncommercial course project. We joined the two files by lead ID, excluded one record whose win date came before first contact, and created the 30-day signup label. [Marketing Funnel by Olist](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist) · [CC BY-NC-SA 4.0 licence](https://creativecommons.org/licenses/by-nc-sa/4.0/)
