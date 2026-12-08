# Pre-registration

Committed before any model is trained or scored. Every later change is listed under "Changes" at the bottom, with its
date and reason; the git history is the record.

## Data
- Amazon Reviews 2023, Video_Games, revision `2b6d039` (see `docs/data_card_video_games.md`).
- Windows from the fixed rule in `src/nextplay/data/split.py`:
  - validation: 2022-03-01 to 2022-09-01
  - test: 2022-09-01 to 2023-03-01
  - holdout: 2023-03-01 to 2023-09-01
- **Model selection uses validation only.** For the test window, every model is refit on all events before
  2022-09-01 with its validation-chosen settings frozen. For the holdout, models are refit on all events before
  2023-03-01, again with settings frozen.
- **The holdout is scored once**, in milestone M7, after `evals/holdout.lock` records the code commit and every
  model's settings. Any re-run is reported as a re-run.

## Evaluation unit
- **Event:** every evaluable event in the window, meaning the user has at least one earlier event.
- **History:** all of the user's events strictly before the event.
- **Candidates:** the full catalogue available at the event's time, minus items already in the history. There are no
  sampled negatives.
- **Per-user score:** the mean over that user's events in the window.
- **System score:** the mean over users, each user weighted equally.
- **Neural models:** trained with 3 seeds. Per-user scores are averaged over the seeds before any comparison, and the
  seed standard deviation of the system score is reported.
- **Slices:**
  - cold-item events: the target has no events before the model's training cutoff
  - light users: at most 2 earlier events (validation median)
  - heavy users: at least 8 earlier events (validation 90th percentile)

## Statistics
- **Bootstrap:** paired bootstrap over users, 10,000 resamples, seed 0. The 95% CI is the percentile interval of
  the mean difference.
- **p-value:** two-sided bootstrap p-value: twice the smaller of the shares of resampled differences at or below 0
  and at or above 0.
- **Correction:** the two primary questions use Holm–Bonferroni at a family-wise α of 0.05. The smaller p-value is
  tested at 0.025, the other at 0.05.

## Q1 (primary): does the two-stage system beat SASRec?
- **System A:**
  - Two-tower retrieval returns the top 200 candidates.
  - The DCN-v2 ranker reorders them.
  - The top 10 are scored, and targets outside the 200 count as misses.
- **System B:** SASRec, scoring the full catalogue.
- **Metric:** NDCG@10 on all evaluable test events. There is one relevant item per event.
- **Verdict:**
  - **beats:** Holm rejects and A − B > 0.
  - **loses:** Holm rejects and A − B < 0.
  - **matches:** Holm does not reject, and the 90% CI of A − B lies within ±5% of B's NDCG@10 (two one-sided
    tests). The README then compares p95 latency from the serving benchmark (M6).
  - **inconclusive:** any other result.

## Q2 (primary): does semantic-ID generative retrieval beat two-tower retrieval on cold items?
- **Systems:** TIGER (RQ-VAE semantic IDs, constrained beam search, cold items in the decoding trie) vs the same
  two-tower model as in Q1.
- **Metric:** Recall@50 on cold-item test events. Users with at least one such event are included.
- **Fairness:** each system tunes one cold-start setting on validation: ε cold-item mixing for TIGER, the ID-dropout
  rate for two-tower. The setting is chosen to maximise cold-item Recall@50 on validation, as long as overall
  validation Recall@50 stays within 5% of that system's best. TIGER without ε is reported as a secondary result.
- **Verdict:** beats, loses or inconclusive, by the same Holm rule.

## Secondary results
Reported with 95% CIs, without claims of significance:
- **Retrieval:** Recall@50 and Recall@100, MRR, catalogue coverage@10.
- **Slices:** NDCG@10 on the cold, light and heavy slices, for every system.
- **Ranker:** AUC. Brier score and ECE before and after calibration, with a reliability plot.
- **Multi-source system:** candidates from two-tower, SASRec, co-visitation and popularity, then DCN-v2.
- **Ablations:** item text, logQ correction, ID dropout, ranker feature groups.
- **Latency:** p50, p95 and p99 per system and per serving stage.
- **LLM reranker:**
  - Sample: 2,000 users drawn uniformly (seed 0) from users with an evaluable test event. Each user's first
    evaluable test event is used.
  - Comparison: the LLM reorders the same 200 candidates as DCN-v2, scored by NDCG@10 with a paired bootstrap.
  - Also reported: latency and cost per 1,000 requests.
- **Scale track:** Amazon Electronics, with the same split rule and protocol. Retrieval and ranking metrics, plus
  serving latency at 1.6M items.

## Sensitivity checks (pre-specified)
- **S1 Catalogue:** all catalogue items are allowed at every event, ignoring availability dates.
- **S2 Holdout volume:** holdout limited to 2023-03 and 2023-04. The data card flags 2023-05 to 2023-08 as low
  volume, which looks like an incomplete crawl.
- **S3 Item dates:** cold-item events whose item is dated by its first event are excluded.

## A/B replay (holdout, once)
- **Arms:** control is SASRec, treatment is the two-stage system. Users with an evaluable holdout event are assigned
  by `sha256("nextplay-ab:" + user_id)`, even = control.
- **Primary metric:** per-user hit@10, the mean over the user's holdout events.
- **Planned before scoring, on the test window:**
  - minimum detectable effect at 80% power and two-sided α = 0.05, with and without CUPED
  - 1,000 A/A re-splits to check the false-positive rate
  - a simulation of daily peeking
- **CUPED covariate:** the user's control-policy hit@10 over their test-window events. Users without test events get
  the mean covariate.
- **Validity check:** sample-ratio mismatch by χ² test; p < 0.001 marks the experiment invalid.
- **Reported:** the difference with a 95% CI (Welch and bootstrap), unadjusted and CUPED-adjusted, and the paired
  offline estimate for comparison.
- **Caveat:** this is an offline replay on logged data, not an online experiment.

## Always reported
All of the above, whether the results are positive, null or negative. The README's "What failed" section is written
from these results.

## Changes
- **M2, before any model was scored.** Clarifications needed to implement the protocol:
  - Every system produces a list of up to 100 items per event, so MRR is MRR@100 for all of them.
  - Short lists are filled with the most popular items before the training cutoff, the same for every system.
  - BPR: users first seen after the cutoff are represented by the mean vector of their history items.
  - Non-neural baselines are tuned by NDCG@10 on a fixed sample of 20,000 validation events (seed 0), then scored on
    all validation events.
