# Model card: PyTorch lead ranker (pytorch-v1)

## Intended use
Rank incoming Olist marketplace leads at first contact so a reviewer can work through the 20 highest
scores in every 100. The score is the chance of a recorded Olist seller signup within 30 days. It is a
course prototype on public stand-in data, not a prediction of Anutio purchases, and it must not be used
to decide who is contacted without a person reviewing the list.

## Model
Embeddings for lead source, landing page and weekday of first contact feed a one-hidden-layer network
(embedding size 4, hidden units 8, 300 full-batch Adam epochs,
learning rate 0.01, weight decay 0.001). Landing pages with fewer than
20 eligible earlier leads share one "rare" embedding.
No IDs or closed-deal fields are used.

## Data
Olist Marketing Funnel (CC BY-NC-SA 4.0). Trained on 4,210 leads whose 30-day outcome
window finished before 2018-04-01.
Training-row fingerprint (SHA-256): `29969d7370764893b085beae7c2d29e2693fbaf6e6a112b623420b8d3051c950`
Model file SHA-256: `ddba77ac7bcae97d9e741ecbe590ec068e47a9c842295972935d4380aaf09495`
Library versions: torch 2.15.0+cpu

## Results
- evaluation: retrospective April 2018 practice run with the checkpoint batching (not the shared framework)
- april_2018_pytorch_signups_in_picks: 56
- april_2018_source_rule_signups_in_picks: 43
- april_2018_scoring_leads: 1352
- april_2018_available_signups: 148
- note: April outcomes were not known on May 1, so this version is not the May decision model

## Limits
- Leads on landing pages with little or no history get the shared "rare" score, so the model rarely
  picks them; in March practice it caught none of the 31 signups on such pages.
- It learns from older leads; when signup rates shift (4.3% in the last practice fold's training data
  and 9.7% across March), sources that improved, such as social, stay ranked low.
- Olist seller signups are a stand-in. Anutio's qualified-prospect outcome and review capacity still
  need sponsor confirmation before any use.
