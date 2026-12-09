# Plan

## Questions
1. Does two-tower retrieval plus a DCN-v2 ranker beat SASRec on NDCG@10, or match it at lower latency?
2. Does semantic-ID generative retrieval (TIGER) beat two-tower retrieval on items unseen in training (Recall@50)?

The exact test, margins and correction are written to `evals/preregistration.md` before any test-window scoring.

## Data and protocol
- Amazon Reviews 2023, Video_Games (main). Electronics (scale track).
- Global time split: train, validation, test, and a holdout scored once.
- k-core filtering uses the training window only. Metadata fields crawled after the events (ratings, price) are banned.
- Metrics rank the full catalogue available at event time. 95% confidence intervals by bootstrap over users.

## Systems
Popularity, co-visitation, BPR, SASRec, two-tower, DCN-v2 ranker, RQ-VAE semantic IDs with a TIGER decoder.

## Milestones
- [x] M0 Repository, tooling, CI
- [x] M1 Data pipeline, time split, leakage checks, data card, pre-registration
- [x] M2 Metrics, results tables, eval gate, baselines
- [x] M3 Two-tower retrieval, ANN index trade-offs, ablations
- [ ] M4 SASRec, DCN-v2 ranker, calibration, multi-source candidates (all but multi-source done; that needs a GPU)
- [ ] M5 Semantic IDs and generative retrieval, cold-start comparison
- [ ] M6 Serving: FastAPI, Redis, Postgres, Docker Compose, Kubernetes (kind) with load tests in CI
- [ ] M7 Test and holdout scoring, offline A/B replay, drift, failure analysis
- [ ] M8 LLM reranker vs DCN-v2: quality, latency, cost
- [ ] M9 Scale track: 1.6M-item retrieval, ranking and serving
- [ ] M10 Demo, report and README
