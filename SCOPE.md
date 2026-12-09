# Project scope — Which incoming leads should the sales team review first?

## Team

AAAi Solutions is working with capstone partner Anutio.

- Sahar ([@sahar1eshraghi-hash](https://github.com/sahar1eshraghi-hash))
- Vedant ([@vedantaxe](https://github.com/vedantaxe))
- Joe ([@joeflaminio](https://github.com/joeflaminio))
- Sonam ([@SonamTsheringHumber](https://github.com/SonamTsheringHumber))
- Bibhash ([@bibhash2oct-gif](https://github.com/bibhash2oct-gif))

## Problem and user

Anutio wants to find qualified prospects across several types of organizations. Once a salesperson has a list of incoming leads, they need to decide whom to review first. We’ll use public data from Olist, a Brazilian marketplace, to test whether a model can help make that decision.

## Decision it supports

Given 100 incoming leads, which 20 should a salesperson review? We assume 20 review spots for this prototype. Anutio’s actual capacity still needs confirmation. A poor ranking uses limited staff time and can leave a promising lead off the list.

## Task and target

Rank each lead at first contact. Count one signup when the lead ID matches an Olist closed deal dated 0 to 30 calendar days after first contact, inclusive. The initial contact form marks entry into the lead list. The closed deal records the merchant’s signup to sell on Olist. For all other usable leads, the outcome is “no signup recorded within 30 days.” Their later status may be unknown.

## Data

We opened Olist’s two official CSVs and matched them by lead ID. Of 8,000 leads, 842 matched a recorded deal. One win predates first contact, leaving 7,999 usable leads and 554 recorded 30-day signups. The first three intake rows showed Feb 1, 2018 / social, Oct 20, 2017 / paid search, and Mar 22, 2018 / organic search. Inputs are limited to source, landing page and information from the first-contact date. The closed-deals file supplies the outcome only. We’ll credit Olist under CC BY-NC-SA 4.0 and keep coded lead, seller and staff IDs out of the demo. [Official dataset and download](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist)

## Success

Our target is at least two additional recorded 30-day signups per 100 incoming leads, on average, in the same 20 review spots. For example, if the rule finds two signups and the model finds four, that batch meets the target. We’ll compare random selection with two simple rules: rank by historical signup rate for each lead source or each landing page. We’ll choose the stronger rule on older validation periods, using only outcomes available at the time. We’ll check whether gains repeat across periods, then test the chosen model once on newer leads. A smaller gain falls below our target. If the model cannot consistently beat the rule, we’ll recommend the rule.

## Deployment

For the final prototype, a salesperson or instructor will open a small Gradio app on a public Hugging Face Space and score a sample lead using its intake information. If the team cannot create a Space, we’ll run the app locally and document the check.

## Risks

- Incomplete follow-up. Use the same 30-day window, exclude the invalid date, and report uncertainty about how long Olist tracked each lead.

- Sparse intake information. Some sources are missing and many landing pages are rare. Use the overall historical rate when a group has too little data.

- Different customers and outcomes. Olist records merchant signups. Before applying the method at Anutio, confirm what makes an organization qualified and test it on approved Anutio data.

## Out of scope

Finding new organizations online, scraping contact details, sending outreach, predicting Anutio purchases, and claiming that follow-up causes signups.

## Capstone link

This gives Anutio a repeatable way to test whether prioritizing prospects is worth staff time. The next sponsor conversation should establish what counts as a qualified prospect, where that outcome is recorded, and how many prospects a rep can review each week.
