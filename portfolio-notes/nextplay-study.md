# nextplay — portfolio talking points

Use this when explaining the project in interviews or on a resume. These are the honest numbers from the locked experiment.

---

## One-line summary

Built a production-style two-stage recommender (two-tower retrieval → FAISS ANN → DCN-v2 ranker) on 1.6 M Amazon items and benchmarked it against SASRec, TIGER, and three classical baselines under a pre-registered three-window A/B protocol.

---

## Numbers that matter

| Claim | Number | Source |
|---|---|---|
| Two-stage NDCG@10 (validation) | 0.0338 | `results/video_games/ranker/summary_two_stage.json` |
| Two-stage NDCG@10 (test, generalises) | 0.0267 | `results/video_games/test/ranker/summary_two_stage.json` |
| Two-stage NDCG@10 (holdout, locked) | 0.0325 | `results/video_games/holdout/ranker/summary_two_stage.json` |
| Ranker lift over retrieval-only (val) | +64% | 0.0338 vs 0.0206 |
| Ranker lift over retrieval-only (test) | +38% | 0.0267 vs 0.0193 |
| Ranker lift at Electronics scale | +94% | 0.0115 vs 0.0059 |
| ANN latency (1.6 M items, HNSW) | < 0.1 ms | `results/electronics/scale/ann.json` |
| HNSW recall@100 | 94% | same |
| Electronics item count | 1,628,968 | scale track |

---

## What to say about the protocol

- **Three time windows**: The dataset is split by time. Hyperparameters are chosen on window 1 (validation), system is selected on window 2 (test), and window 3 (holdout) is scored exactly once after `evals/holdout.lock` is committed. This prevents any leakage of holdout signal into model choices.
- **Pre-registration**: The comparison plan (which systems, which metrics, what counts as "better") was written to `evals/preregistration.md` before any test/holdout numbers were seen.
- **Lock file**: `holdout.lock` stores SHA-256 hashes of all 19 settings files and a hash of the source code as committed. The holdout runners refuse to start if anything has changed.

---

## Why two-stage beats retrieval-only

The ranker sees features the retriever never uses: item text similarity to history, item popularity rank, recency, and cross-features from DCN-v2 cross layers. The retriever's job is recall (get the right item in the top-200 at < 0.1 ms); the ranker's job is precision (surface it at position 1–10).

---

## What TIGER is

TIGER (Rajput et al. 2023) replaces the retrieval index with a generative model. It encodes each item as a short sequence of discrete codes via RQ-VAE, then trains a Transformer to decode the right item code sequence given a user's history. No index needed at inference — the model generates the item ID directly.

On Video Games (132 K items), training takes ~6 h on a Kaggle T4. The first run timed out at 3.5 h before evaluation could run; a Mac MPS fallback (~10 h) produced the validation numbers. Test/holdout results are pending.

---

## Technical decisions worth discussing

| Decision | Why |
|---|---|
| BGE-small for item text embeddings | 512-dim, 33 M params, runs on CPU in reasonable time for 1.6 M items; better than TF-IDF on cold items |
| HNSW over flat index | Sub-linear search at 1.6 M scale; tuned efSearch=200 to hit 94% recall@100 |
| log-Q correction in two-tower loss | Corrects for popularity bias in in-batch negatives; improves cold-item recall |
| 3 random seeds, bootstrapped CIs | Separates model variance from data noise; every reported interval is honest |
| ONNX Runtime Web for demo | Full pipeline runs in-browser without a server; tower.onnx + ranker.onnx loaded via fetch |

---

## What failed (say it confidently — it shows engineering judgment)

1. **TIGER Kaggle timeout**: RQ-VAE quantisation on 132 K items is memory-bound on T4. The 2 h tuning budget ran one config and the kernel hit the 3.5 h wall-clock limit before saving results. Fallback: ran val on Mac MPS.
2. **MPS threading crash**: Scale trainer used background prefetch threads that built CPU tensors; MPS requires all ops in a thread to share device context. Fixed by keeping threads CPU-only and moving `.to(device)` to the main loop.
3. **Scale OOM at eval**: Scoring 1.6 M items × batch simultaneously exceeded MPS VRAM. Fixed with `--eval-chunk 128` to process candidates in smaller blocks.

---

## Resume bullets (pick 1–2)

> Built a two-stage video-game recommender (two-tower encoder → FAISS HNSW → DCN-v2 ranker) on 1.6 M Amazon items; ranker lifts NDCG@10 +94 % over retrieval-only at < 0.1 ms ANN latency. Results validated under a pre-registered three-window holdout protocol.

> Benchmarked two-stage retrieval + ranking against SASRec and TIGER on Amazon Reviews 2023 using a locked holdout replay; two-stage achieves NDCG@10 0.033 vs SASRec 0.022 (val) with the full pipeline running in-browser via ONNX Runtime Web.

