# Data card: Prioritizing incoming sales leads

## Source and licence

Olist published the two source files on Kaggle under CC BY-NC-SA 4.0. We credit Olist, use the data for this noncommercial course project, and apply the same licence if we share adapted data. Our changes are the lead-ID join, one date-based exclusion and the 30-day signup label. [Official dataset](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist) · [Licence terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

Download and extract both CSVs into the same local folder outside Git. From the repository root, run the following with Python 3.11 or later, replacing the example path with your folder. The loader prints the audit counts.

```powershell
python -B olist_checkpoint.py "C:\path\to\Olist-AIGC5005"
```

## Kind of data

Olist describes this as a random sample of real, anonymized marketing-qualified leads from Brazilian merchants who requested contact about selling on its marketplace. AAAi Solutions uses it as a public stand-in to test how to rank incoming leads. Anutio serves several types of organizations and will need its own definition of a qualified prospect.

## Size and columns

| File or table | Rows | Columns | What one row represents |
|---|---:|---:|---|
| `olist_marketing_qualified_leads_dataset.csv` | 8,000 | 4 | One incoming lead ID |
| `olist_closed_deals_dataset.csv` | 842 | 14 | One recorded seller signup, linked to a lead ID |
| Local labelled table | 7,999 | 5 | One usable lead, including leads with no matching deal |

We start with every intake row and look up its deal by `mql_id`. All 842 deals matched exactly one intake row. One matched deal had a win date two days before first contact, so we excluded that lead from the timed analysis.

| Column | Meaning | Known at first contact? | Use and reason |
|---|---|---|---|
| `mql_id` | Coded lead ID in both files | Yes | Join and align rows only. An identifier gives no useful intake description. |
| `first_contact_date` | Date the lead first contacted Olist | Yes | Time ordering, calendar features and the start of the label window. |
| `landing_page_id` | Coded page where the lead entered | Yes | Input and grouping field for the landing-page rule. |
| `origin` | Acquisition source, such as referral or paid search | Yes, when recorded | Input and grouping field for the source rule. Retain leads with a missing source. |
| `signup_30d` | Our derived indicator of a recorded signup within 30 days | No | Outcome for training and evaluation only. |

The closed-deal fields below are available only on matched records in this release. Using them to rank incoming leads would reveal which leads later had recorded deals.

| Closed-deal columns | Meaning | Use |
|---|---|---|
| `won_date` | Date and time Olist recorded the win | Calendar date used only to define the outcome and check chronology. |
| `seller_id`, `sdr_id`, `sr_id` | Coded seller, sales development representative and sales representative IDs | Excluded from inputs and demo. |
| `business_segment`, `business_type` | Merchant’s market segment and type of business | Excluded from inputs. |
| `lead_type`, `lead_behaviour_profile` | Sales-team classifications of lead type and behaviour | Excluded from inputs. |
| `has_company`, `has_gtin` | Flags for having a company and product trade item numbers | Excluded from inputs. |
| `average_stock`, `declared_product_catalog_size`, `declared_monthly_revenue` | Stock level, reported catalogue size and reported monthly revenue | Excluded from inputs. |

## Label

Olist recorded the win event. Our team chose the 30-day window. Set `signup_30d = 1` if the same lead has a recorded win from day 0 through day 30 after first contact, inclusive. The intake form itself only marks entry into the lead list.

Of the **7,999 usable leads**, **554 (6.93%)** have label 1. The other **7,445 (93.07%)** have label 0. That group includes **287** who signed up after day 30 and **7,158** with no matching deal. For the unmatched leads, the files establish only that a signup was absent from this release. Their ultimate outcome is unknown.

## Quality

- **Duplicates and dates.** Both CSVs have zero duplicate rows and zero repeated lead IDs. First contacts span June 14, 2017 through May 31, 2018. Recorded wins span December 5, 2017 through November 14, 2018. After the one exclusion, the 841 matched wins took 0 to 427 days, with a median of 14 days.
- **Follow-up.** The newest intake date is 167 days before the last recorded win, and 77 valid wins took longer than 167 days. The last win date does not establish when tracking ended for each lead. May 2018 is reserved for the final test. When scoring an earlier practice period, use historical labels only from leads whose 30th day finished before that period began.
- **Missing intake values.** Across all 8,000 intake rows, 60 sources are blank and another 1,099 contain the literal category `unknown`. The other three intake columns are complete. There are 495 distinct landing pages, of which 247 appear only once. Each simple rule uses its group’s own rate at 20 or more eligible historical leads. Sparse, blank or unseen groups receive the overall rate from that same eligible history.
- **Missing deal values.** Among the 842 deals, blanks occur in `business_segment` (1), `lead_type` (6), `lead_behaviour_profile` (177), `business_type` (10), `declared_product_catalog_size` (773), `average_stock` (776), `has_gtin` (778) and `has_company` (779). All other deal fields are complete, including the join key and win date.

## Bias and privacy

Only merchants who had already requested contact could enter this sample. Olist also notes that one seller may enter through more than one source, so distinct lead IDs do not guarantee distinct businesses. The data can test whether a ranking finds more recorded signups in a fixed review budget. It cannot establish which organizations Anutio should prospect, whether they would buy, or whether contacting them caused a signup.

The files contain coded lead, seller and staff identifiers. Keep these out of the demo and report aggregate results. The project uses only the three intake fields listed above to score a new lead.

## Fingerprint

Vedant recorded **5,344 eligible training rows**. Each lead’s full 30-day signup window ended before May 1, 2018. March 31, 2018 was the latest eligible first-contact date. [Training split](FINAL_EVALUATION.md#training-fingerprint)

**SHA-256** `9ed591393a2b45d2bc57c81493347a554f36c6ba15405cad3316b50ed5ed94ce`

To reproduce the fingerprint on those training rows, use [`fingerprint` in practice_splits.py](practice_splits.py#L45):

1. Sort the rows by `first_contact_date`, then by `mql_id` for leads contacted on the same day.
2. Keep all five fields in each row: `mql_id`, `first_contact_date`, `landing_page_id`, `origin`, and `signup_30d`. Write dates as `YYYY-MM-DD` and keep the signup label as the integer 0 or 1.
3. Serialize the ordered list with `json.dumps(records, sort_keys=True, separators=(",", ":"), ensure_ascii=False)`. Encode that string as UTF-8 and take its SHA-256 hexadecimal digest.

## Confidentiality statement

Under the AAAi Solutions project plan, the public repository contains the scope, code, tests and team documentation. The raw Olist CSVs and locally derived labelled table stay outside Git. No Anutio lead records, internal documents or credentials are used in this prototype.
