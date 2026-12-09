# nextplay

What should you play next? A two-stage recommender (two-tower retrieval, FAISS, DCN-v2 ranking) compared with
semantic-ID generative retrieval (TIGER) on Amazon Reviews 2023.

**Status: in development.** Every number here is generated from files in `results/` and checked in CI.

## Results so far: baselines

<!-- results:start -->

Validation window, Video_Games: 72,833 events from 52,905 users (11,234 on cold items). Means over users with 95% bootstrap intervals. Popularity, co-visitation, BPR and SASRec cannot recommend unseen items, so their cold-item recall is 0 by construction. The two-stage row ranks only the 200 retrieved candidates; targets outside them count as misses. Test and holdout are not scored yet.

| System | NDCG@10 | Recall@50 | Recall@100 | Cold-item Recall@50 | Coverage@10 |
|---|---|---|---|---|---|
| BPR matrix factorisation | 0.0118 [0.0111, 0.0125] | 0.0480 [0.0463, 0.0497] | 0.0669 [0.0650, 0.0690] | 0.0000 [0.0000, 0.0000] | 10.65% |
| Co-visitation | 0.0189 [0.0180, 0.0198] | 0.0676 [0.0657, 0.0697] | 0.0966 [0.0943, 0.0990] | 0.0000 [0.0000, 0.0000] | 18.11% |
| Popularity | 0.0192 [0.0183, 0.0201] | 0.0891 [0.0867, 0.0914] | 0.1282 [0.1255, 0.1309] | 0.0000 [0.0000, 0.0000] | 0.01% |
| Two-tower (retrieval only, 3 seeds) | 0.0206 [0.0198, 0.0214] | 0.1159 [0.1135, 0.1183] | 0.1668 [0.1640, 0.1696] | 0.0027 [0.0020, 0.0035] | 0.75% |
| SASRec (3 seeds) | 0.0222 [0.0213, 0.0231] | 0.0940 [0.0919, 0.0962] | 0.1315 [0.1289, 0.1340] | 0.0000 [0.0000, 0.0000] | 11.01% |
| Two-stage: two-tower top 200 + DCN-v2 (3 seeds) | 0.0338 [0.0327, 0.0349] | 0.1397 [0.1371, 0.1424] | 0.1876 [0.1847, 0.1906] | 0.0047 [0.0037, 0.0058] | 1.51% |

<!-- results:end -->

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
