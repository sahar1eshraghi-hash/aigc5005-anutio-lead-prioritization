## Data availability and quality

We used Olist’s public data to test a sales decision: **if a team can review only 20 out of every 100 incoming leads, which 20 should it review first?** Olist records merchants who asked about selling on its marketplace. This gives us a way to test the ranking method. Anutio would still need to define what makes a prospect qualified across the organizations it serves. [Official Olist dataset](https://www.kaggle.com/datasets/olistbr/marketing-funnel-olist)

We matched **8,000 incoming leads** to **842 recorded deals** by lead ID. One deal was dated two days before first contact, so we excluded that row. Of the **7,999 usable leads**, **554 (6.93%)** had a recorded signup within 30 days, **287** signed up later, and **7,158** had no matching deal. We counted signups from day 0 through day 30, inclusive. The files do not say how long Olist tracked every lead, so an unmatched lead’s eventual outcome is unknown. [Verified data card](DATA.md)

At first contact, we can use the lead’s source, landing page and contact date. Some pages have very little history: **247 of 495 landing pages appeared only once**. To avoid giving a page a perfect score based on a single signup, our simple rules use the overall historical signup rate until a source or page has at least **20 earlier leads** whose 30-day window has finished.

**Final results and verdict — pending.** After Vedant runs the May test, we’ll report how many recorded signups the model and the strongest simple rule each captured in the same review spots, the difference per 100 incoming leads, and whether it met our target of **two extra signups per 100**.
