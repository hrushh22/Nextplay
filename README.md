# nextplay

What should you play next? A two-stage recommender (two-tower retrieval, FAISS, DCN-v2 ranking) compared with
semantic-ID generative retrieval (TIGER) on Amazon Reviews 2023.

**Status: in development. There are no results yet.** Every number added here will be generated from files in
`results/`.

- [Plan and milestones](PLAN.md)
- [Design decisions](decisions.md)
- [Third-party data and licences](THIRD_PARTY.md)

## Development

```bash
make setup   # install pinned dependencies with uv
make check   # lint, type-check, tests
```
