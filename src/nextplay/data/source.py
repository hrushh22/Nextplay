"""Where the raw data comes from. Files are streamed line by line, never stored, so the 28 GB Electronics category
fits a free Kaggle session as easily as Video_Games."""

from __future__ import annotations

import urllib.request
from collections.abc import Iterator
from pathlib import Path

REPO = "McAuley-Lab/Amazon-Reviews-2023"
REVISION = "2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e"  # pinned 2026-12-08


def url(category: str, kind: str) -> str:
    """kind is 'reviews' or 'meta'."""
    path = (
        f"raw/review_categories/{category}.jsonl" if kind == "reviews" else f"raw/meta_categories/meta_{category}.jsonl"
    )
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{path}"


def lines(location: str | Path) -> Iterator[bytes]:
    """Yield raw lines from a URL (streamed) or a local file."""
    if isinstance(location, str) and location.startswith("https://"):
        request = urllib.request.Request(location, headers={"User-Agent": "nextplay-data"})
        with urllib.request.urlopen(request, timeout=120) as response:
            yield from response
    else:
        with open(location, "rb") as handle:
            yield from handle
