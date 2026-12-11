# Decisions

Each entry: options considered, choice, why, and what would change it.

## 1. Main dataset: Amazon Reviews 2023, Video_Games
- **Options:** Video_Games; other mid-size Amazon categories; MovieLens-32M; MIND.
- **Choice:** Video_Games.
- **Why:** item text for semantic IDs, second-level timestamps for time splits, new releases give real cold-start
  items, and the catalogue is small enough to demo in a browser.
- **Would change it:** too few cold-start events in the test window to give a usable confidence interval.

## 2. Filtering without future information
- **Options:** the usual 5-core over the whole timeline; k-core on the training window only.
- **Choice:** training window only.
- **Why:** full-timeline filtering keeps only users and items that later became active, which leaks the future and
  removes the hardest cold-start items.
- **Would change it:** nothing; published numbers that use full-timeline filtering are not comparable and are not
  quoted as baselines.

## 3. Full-catalogue ranking
- **Options:** rank the target against sampled negatives; rank against the whole catalogue.
- **Choice:** whole catalogue.
- **Why:** sampled metrics can reorder models (Krichene and Rendle, KDD 2020).
- **Would change it:** a catalogue too large to score exactly; then the approximation is stated next to the number.

## 4. Split outcome and the incomplete final months
- **What happened:** the fixed rule (committed in `1c7d0b1` and `7a804fc`, before the data was read) chose 6-month
  windows: validation from 2022-03, test from 2022-09, holdout 2023-03 to 2023-09. 3 and 4 months gave too few
  cold-item events in the holdout.
- **Problem found after the run:** monthly volume falls from about 38K (2023-03) to 5K (2023-08), likely an incomplete
  crawl. The rule only drops a partial *final* month.
- **Options:** change the rule and rerun; keep the split and disclose the problem.
- **Choice:** keep the split. Changing a pre-committed rule after seeing the data is the mistake the rule exists to
  prevent. The data card flags low-volume months, and sensitivity check S2 scores the holdout on 2023-03 and 2023-04
  only.
- **Would change it:** a result that differs between the full holdout and S2. That would be reported, not hidden.

## 5. Product-details keys
- **Choice:** only the two date keys are read from product details. "Best Sellers Rank", "Customer Reviews",
  "Pricing" and "Is Discontinued By Manufacturer" describe the item in 2023 and are marked crawl-time in the data
  card.
- **Why:** any of them as a feature would let a model know in 2021 how an item sold by 2023.
- **Would change it:** nothing for those four. Other keys (manufacturer, platform, rating) may become item features
  after review in M3.

## 6. How hard the baselines were tuned
- **What happened:** the first search left every winner at the edge of its grid. Widening it twice, with recency
  options, raised validation NDCG@10 from 0.0180 to 0.0192 (popularity), 0.0137 to 0.0189 (co-visitation) and
  0.0079 to 0.0118 (BPR), each scored on all validation events.
- **Left at an edge:** co-visitation's popularity penalty is at 1.0, the end of that scale. BPR's regularisation is at
  the lowest value tried (0.0005).
- **Choice:** stop here. BPR is far behind both other baselines.
- **Why it matters:** a later model that only beats an untuned baseline has shown nothing.
- **Would change it:** a final system whose margin over these baselines is small.

## 7. What the ranker learns from
- **Problem:** if the ranker trains on candidates from a retriever that has already seen those events, the retrieval
  score looks far better in training than it ever will be when serving.
- **Choice:** for a cutoff c, the ranker learns from the 183 days before c, with a retriever and item statistics
  fitted only on older data. The window is then scored with models fitted on everything before c. The older retriever
  runs a fixed number of epochs, so the ranker's labels do not decide when it stops.
- **Cost:** two retrievers per seed, and the ranker trains on a slightly weaker retriever than the one it reorders.
- **Would change it:** a stream of logged impressions, where the scores shown at the time could be replayed.

## 8. How hard SASRec was tuned
- **Why:** it is the system the two-stage design must beat, so an under-tuned SASRec would make a win meaningless.
- **First round:** embedding size {64, 128} and dropout {0.2, 0.5}. The winner (64, 0.2) was the smallest of both.
- **Second round:** one change at a time from the best so far: dropout 0.1, a 730-day and a 365-day training period,
  size 32. Chosen by validation NDCG@10, like the first.
- **Round 2 result:** size 32 won (validation-sample NDCG@10 0.0240, against 0.0226 for 64); dropout 0.1, a
  730-day period and, on size 32, a 365-day period all lost. Full-validation NDCG@10 rose from 0.0212 to 0.0222.
- **Round 3:** size 32 is again the smallest tried, so size 16 and dropout 0.1 on the best setting, then stop.
- **Round 3 result:** size 16 (0.0223) and dropout 0.1 on size 32 (0.0225) both lost to size 32 with dropout 0.2
  (0.0240 on the tuning sample). Tuning stops here; SASRec's reported setting is size 32, dropout 0.2, all history.

## 9. Two-tower training length and grid
- **What happened:** in the first two-tower run nearly every training run peaked in its last or second-to-last epoch
  of the 10 allowed, so the cap, not early stopping, ended training. Of its grid, temperature 0.1 and a 730-day
  period won against 0.05 and all history.
- **Choice:** rerun with up to 30 epochs (patience 3) and a grid moved past those edges: temperature {0.1, 0.2},
  period {365, 730} days. Everything else, including the ID-dropout rule, is unchanged. Validation only; test and
  holdout are untouched.
- **First run:** kept in the git history (commit 91bfbad): NDCG@10 0.0203, Recall@100 0.1531.
- **Second run result:** temperature 0.2 and a 365-day period won. Full-validation NDCG@10 0.0206, Recall@100
  0.1668 (from 0.1531).

## 10. Ranker settings and what the ablations showed
- **Grid:** four DCN-v2 shapes (1, 2 or 3 cross layers on a 64-32 MLP; 2 cross layers on 128-64), chosen by
  NDCG@10 on the ranker's own early-stopping users. One cross layer on 64-32 won, but the four lie within 0.0017
  of each other on the tuning sample, so shape matters little here.
- **Epoch cap:** the winner ran all 20 epochs (best epoch 17). Its curve was flat from epoch 10 (0.0303 to
  0.0308), so the cap was not raised: unlike the two-tower case (entry 9), more epochs would add little.
- **Ablations (validation NDCG@10, 3 seeds):** removing popularity features costs the most (0.0338 to 0.0270),
  then co-visitation (0.0289), content (0.0317) and user features (0.0322). Removing the retrieval features
  changes nothing (0.0339; paired difference −0.0001 [−0.0007, 0.0004]): the ranker gets its gain from
  combining other signals on the retrieved 200, not from the retriever's score.
- **Consequence:** the multi-source system (two-tower, SASRec, co-visitation and popularity candidates) is
  worth building, because the candidate set, not the retriever score, is what the ranker depends on. Only 23% of
  targets are in the two-tower top 200, which caps Recall@200.
- **Would change it:** a test-window result in which the gap to SASRec closes, which would point to validation
  overfitting in the ranker's choices.

## 11. GPU steps on the Mac's Apple GPU when it is free

- **Decision:** GPU steps whose inputs are the data tables, item text vectors and committed rank files (TIGER,
  SASRec test and holdout refits) may run on the development Mac (Apple M4, PyTorch MPS) through
  scripts/local_job.py instead of waiting for Kaggle GPU hours. The run uses a worktree of a commit and the
  committed frozen settings, exactly as the Kaggle job does, and each results folder records where it ran
  (local_run.json, and `device` in the summaries).
- **Why:** nextplay has at most 10 Kaggle GPU hours before the deadline, and they open on Dec 11. Running the
  primary systems on the Mac frees those hours for the LLM reranker and the Electronics scale track.
- **TIGER tuning cap:** the Kaggle job capped tuning at 2 hours so that the larger TIGER option could be skipped
  to protect the GPU quota. The Mac has no quota, so the cap is lifted (`--tuning-hours 99`) and both
  pre-registered options are trained; this is the full search the pre-registration describes.
- **Cost:** results are not bit-identical across hardware. TIGER's validation and test runs are both on the Mac.
  SASRec was tuned on Kaggle; its refits reuse the validation settings and epoch counts, so a different device
  changes only floating-point noise, which the three seeds already measure. Each results folder says which
  device produced it.
- **Update (Dec 10): TIGER and SASRec went back to Kaggle; the Mac runs the Electronics scale track.** On the
  M4's GPU one TIGER epoch took 30 minutes (GPU at 99%), and SASRec did not finish a single epoch in 3 h 45 min
  (a Kaggle T4 takes about 70 s). Both feed batches whose shapes change from batch to batch (TIGER's beam search,
  SASRec's length-limited batches), and PyTorch's MPS backend builds a new compute graph for each new shape. No
  results came from either Mac run; both were stopped and their systems run on Kaggle as first planned, so TIGER
  and SASRec results all come from CUDA. The scale track's embedding step runs at 182 items/s on the M4 GPU
  (74 on its CPU), about 2.5 h for 1.6M items, and its two-tower uses fixed-size batches, so X1 runs on the Mac
  (scripts/local_job.py scale-*). Its two-tower training cap is raised from 1.5 to 8 hours per model, so the
  fixed 5 epochs complete on slower hardware.

  Update, Dec 10 (embedding): all 1.6M item vectors were computed on the Mac across several resumed sessions, the
  first 683,008 on its GPU (MPS) and the rest on its CPU. embed.json's `devices`, `seconds` and `dtype` text describe
  only the last session (and its "on GPU" wording does not apply to the CPU part), so they are not a throughput
  figure. The first Mac two-tower attempt stopped after a minute with a device error: the batch-preparation thread
  was copying to the Mac GPU while training used it. Off CUDA the copy now happens on the main thread.
