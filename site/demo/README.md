# In-browser demo bundle

Built by the `export` step (scripts/kaggle_job.py, `python -m nextplay.serving.export`) and scripts/export_demo.py.

- Models: the validation-window two-tower (`twotower_s0.pt`) and DCN-v2 ranker (`dcn_s0.pt`) saved by the `twotower` and `ranker` jobs. The test-window refits save no two-tower weights and no calibrator, so they cannot be exported.
- The calibrator is refit by the export job the way the ranker job fits it (held-out users, base two-tower seed 0).
- Trimmed catalogue: only the 20,000 most popular of 137,260 items are included (13.8 MB in total), so retrieval searches only those.
- Contents: item ids, item titles and model values only. No reviews, ratings, user ids or user histories.
- `examples.json` holds hand-made example histories (catalogue titles picked by hand), not real users.
