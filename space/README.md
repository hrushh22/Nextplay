---
title: nextplay recommender API
emoji: 🎮
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Two-stage game recommender (two-tower + DCN-v2) as a FastAPI service
---

# nextplay: FastAPI demo

A two-stage recommender for video games: two-tower retrieval, then a DCN-v2 ranker, served with FastAPI.
The always-on demo that runs in your browser is the GitHub Pages site; this Space is the server version and may sleep
when idle.

- `GET /health`
- `POST /recommend` with `{"history": [item ids, oldest first], "k": 10, "explain": true}`
- `GET /docs` for the interactive API

This Space keeps its catalogue in SQLite and user histories in memory, so state resets on restart. Production uses
Redis and Postgres (see the repository's Compose and Helm files).

Artifacts: if `artifacts/` holds a real export (the demo slice: item ids, titles and model-derived vectors only, no
review text, ratings or user ids) the service uses it. Otherwise it builds random synthetic artifacts at start,
and its recommendations mean nothing. `GET /health` reports the catalogue size.

Code, results and report: https://github.com/hrushh22/nextplay
