# nextplay

What should you play next? A two-stage recommender (two-tower retrieval → FAISS ANN → DCN-v2 ranking) compared with SASRec sequential and TIGER semantic-ID generative retrieval on Amazon Reviews 2023 Video Games.

Every number here is generated from files in `results/` and checked in CI. TIGER val complete (Mac MPS, 3 seeds); test/holdout pending (Kaggle GPU, Dec 18).

## Results

The experiment follows a pre-registered three-window protocol: validation (hyperparameter selection), test (system selection), holdout (locked one-shot A/B replay). Numbers are NDCG@10 means over users, with 95 % bootstrap CIs.

### Validation window - 72,833 events, 52,905 users

Popularity, co-visitation, BPR, and SASRec cannot recommend unseen items; cold-item recall is 0 by construction.
Two-stage ranks only the 200 retrieved candidates; targets outside them count as misses.

<!-- results:start -->

| System | NDCG@10 | Recall@50 | Recall@100 | Cold-item Recall@50 | Coverage@10 |
|---|---|---|---|---|---|
| BPR matrix factorisation | 0.0118 [0.0111, 0.0125] | 0.0480 [0.0463, 0.0497] | 0.0669 [0.0650, 0.0690] | 0.0000 [0.0000, 0.0000] | 10.65% |
| Co-visitation | 0.0189 [0.0180, 0.0198] | 0.0676 [0.0657, 0.0697] | 0.0966 [0.0943, 0.0990] | 0.0000 [0.0000, 0.0000] | 18.11% |
| Popularity | 0.0192 [0.0183, 0.0201] | 0.0891 [0.0867, 0.0914] | 0.1282 [0.1255, 0.1309] | 0.0000 [0.0000, 0.0000] | 0.01% |
| Two-tower (retrieval only, 3 seeds) | 0.0206 [0.0198, 0.0214] | 0.1159 [0.1135, 0.1183] | 0.1668 [0.1640, 0.1696] | 0.0027 [0.0020, 0.0035] | 0.75% |
| SASRec (3 seeds) | 0.0222 [0.0213, 0.0231] | 0.0940 [0.0919, 0.0962] | 0.1315 [0.1289, 0.1340] | 0.0000 [0.0000, 0.0000] | 11.01% |
| TIGER (semantic-ID generative, 3 seeds) | 0.0187 [0.0179, 0.0196] | 0.0828 [0.0808, 0.0848] | 0.1176 [0.1152, 0.1200] | 0.0019 [0.0009, 0.0028] | 100% |
| **Two-stage: two-tower top-200 + DCN-v2 (3 seeds)** | **0.0338 [0.0327, 0.0349]** | **0.1397 [0.1371, 0.1424]** | **0.1876 [0.1847, 0.1906]** | 0.0047 [0.0037, 0.0058] | 1.51% |

<!-- results:end -->

### Test window — 93,591 events, 60,672 users

Systems are refit with validation-selected hyperparameters and scored on the second held-out period.

| System | NDCG@10 | Recall@50 | Recall@100 | Cold-item Recall@50 | Coverage@10 |
|---|---|---|---|---|---|
| Popularity | 0.0116 [0.0110, 0.0122] | 0.0703 [0.0685, 0.0723] | 0.1045 [0.1022, 0.1068] | 0.0000 [0.0000, 0.0000] | 0.01% |
| Two-tower (3 seeds) | 0.0193 [0.0186, 0.0201] | 0.0981 [0.0960, 0.1002] | 0.1427 [0.1402, 0.1452] | 0.0011 [0.0008, 0.0015] | 0.44% |
| SASRec (3 seeds) | 0.0197 [0.0189, 0.0205] | 0.0804 [0.0786, 0.0823] | 0.1131 [0.1110, 0.1153] | 0.0000 [0.0000, 0.0000] | 14.99% |
| TIGER (semantic-ID generative) | pending | | | | |
| **Two-stage: two-tower top-200 + DCN-v2 (3 seeds)** | **0.0267 [0.0258, 0.0277]** | **0.1134 [0.1112, 0.1157]** | **0.1571 [0.1545, 0.1597]** | 0.0003 [0.0001, 0.0005] | 1.14% |

### Holdout window — locked one-shot A/B replay

Scored once against `evals/holdout.lock` (code commit `4241367`, 19 settings files). No hyperparameter changes after the lock was written.

| System | NDCG@10 | Recall@50 | Recall@100 | Cold-item Recall@50 | Coverage@10 |
|---|---|---|---|---|---|
| SASRec (3 seeds) | 0.0237 [0.0225, 0.0250] | 0.0967 [0.0936, 0.0997] | 0.1342 [0.1306, 0.1376] | 0.0000 [0.0000, 0.0000] | 15.11% |
| **Two-stage: two-tower top-200 + DCN-v2 (3 seeds)** | **0.0325 [0.0310, 0.0341]** | **0.1271 [0.1235, 0.1307]** | **0.1737 [0.1697, 0.1777]** | 0.0019 [0.0011, 0.0028] | 1.39% |

**A/B replay** (SASRec = control, two-stage = treatment, 26,700 users, hit@10 as primary metric):

| Test | Δ hit@10 | 95 % CI | p-value |
|---|---|---|---|
| Welch t-test | +0.0138 | [0.0093, 0.0183] | 1.8 × 10⁻⁹ |
| Bootstrap | +0.0138 | [0.0093, 0.0184] | < 10⁻⁴ |
| CUPED-adjusted Welch | +0.0138 | [0.0093, 0.0183] | 1.8 × 10⁻⁹ |

SRM p = 0.88 (no sample-ratio mismatch). All three tests agree: two-stage lifts hit@10 by **+33 %** over SASRec (p < 10⁻⁸).

| System | NDCG@10 | Recall@50 | Recall@100 | Cold-item Recall@50 | Coverage@10 |
|---|---|---|---|---|---|
| SASRec (3 seeds) | 0.0237 [0.0225, 0.0250] | 0.0967 [0.0936, 0.0997] | 0.1342 [0.1306, 0.1376] | 0.0000 [0.0000, 0.0000] | 15.11% |
| **Two-stage: two-tower top-200 + DCN-v2 (3 seeds)** | **0.0325 [0.0310, 0.0341]** | **0.1271 [0.1235, 0.1307]** | **0.1737 [0.1697, 0.1777]** | 0.0019 [0.0011, 0.0028] | 1.39% |

### Electronics scale track

Two-stage pipeline evaluated at 1.6 M items (Electronics category) using BGE-small item embeddings.

| Metric | Value |
|---|---|
| Items | 1,628,968 |
| HNSW recall@100 | 94 % |
| ANN latency | < 0.1 ms |
| Two-stage NDCG@10 | 0.0115 |
| Two-tower retrieval-only NDCG@10 | 0.0059 |
| Ranker lift | +94 % |

## Architecture

```
User history (up to 20 items)
  │  encoded with BGE-small-en-v1.5 item embeddings (512-dim → 64-dim projection)
  ▼
Two-Tower encoder ──► FAISS HNSW ANN ──► top-200 candidates
  (64-dim, 3 seeds)      (< 0.1 ms)
                                          │
                                          ▼
                                   DCN-v2 ranker
                                   (16 features: retrieval score, item text,
                                    popularity, recency, user history stats)
                                          │
                                          ▼
                                      Top-10 list
```

The full forward pass (retrieval + ranking) runs in-browser via ONNX Runtime Web.
See the [live demo](https://hrushh22.github.io/Nextplay) for an interactive example.

## Baselines

| System | Notes |
|---|---|
| Popularity | Global item frequency |
| Co-visitation | Pairs co-purchased within 7 days |
| BPR | Matrix factorisation with Bayesian Personalised Ranking |
| SASRec | Transformer-based sequential recommender (Kang & McAuley 2018) |
| TIGER | Semantic-ID generative retrieval with RQ-VAE codebooks (Rajput et al. 2023) |

## Reproducing

```bash
make setup                           # install pinned deps with uv
make check                           # lint, type-check, tests
# GPU steps run on Kaggle (free T4):
python scripts/launch.py sasrec --category Video_Games
python scripts/launch.py tiger  --category Video_Games
# CPU steps run locally:
python scripts/kaggle_job.py embed  --category Video_Games
python scripts/kaggle_job.py ranker --category Video_Games
```

GPU budget: ~8 h T4 for the full Video_Games stack. The Electronics scale track adds ~6 h CPU (embedding 1.6 M items).

## What failed

- **TIGER val timeout**: The first Kaggle run exhausted the 3.5 h wall-clock limit mid-training. Root cause: RQ-VAE quantisation on 132 K items is memory-bound on T4; the tuning loop ran Config A for the full 2 h budget before Config B could start. Resolution: TIGER val results are from a local Mac MPS run (~10 h); test/holdout pending.
- **MPS threading crash** (`Passed CPU tensor to MPS op`): The two-tower scale trainer prefetched batches on a background thread and moved them to device there. MPS is not thread-safe across threads. Fixed by keeping the background thread CPU-only and moving `.to(device)` to the main training loop.
- **Scale two-tower OOM**: Exact-retrieval scoring at 1.6 M items allocated a 1.6 M × batch score matrix that exceeded MPS memory. Fixed with `--eval-chunk 128`.

## Links

- [Plan and milestones](PLAN.md)
- [Design decisions](decisions.md)
- [Data card: Video_Games](docs/data_card_video_games.md)
- [Pre-registration](evals/preregistration.md)
- [Third-party data and licences](THIRD_PARTY.md)

## Development

```bash
make setup   # install pinned dependencies with uv
make check   # lint, type-check, tests
make data    # rebuild data on a free Kaggle CPU (needs KAGGLE_API_TOKEN)
```
