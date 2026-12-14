# Model card for logreg-final-v1

## Intended use

Rank incoming Olist leads for a team with 20 review spots
per 100 incoming leads.
The score estimates whether Olist will record a seller signup
within 30 days of first contact.

## Model

Logistic regression in scikit-learn 1.9.1 (max_iter=1000, random_state=42).
It uses lead source and landing page as categories, plus contact month and weekday as numeric inputs.
Model file SHA-256: `4c391ce7666bb2dc83219e5e3fbc5b27a81471baba30077bb1eda47523cb8487`.

## Data

Training used 5,344 Olist leads whose full signup window ended
before 2018-05-01.
Training fingerprint (SHA-256): `9ed591393a2b45d2bc57c81493347a554f36c6ba15405cad3316b50ed5ed94ce`.

## Results

The team evaluated `logreg-final-v1` once on May leads.
In that test, each method reviewed 260 of 1,303 incoming leads.
Logistic regression captured 43 recorded signups and the landing-page rule captured
35. The gain of 0.614 per 100 incoming leads
missed the target of 2.

## Limits

A recorded Olist signup measures marketplace activity. Anutio still needs its own definition of a qualified
prospect and a test on its own leads. This comparison measures which signups the rankings captured.
It cannot establish whether contacting a lead caused a signup.
