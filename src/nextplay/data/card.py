"""Data card: statistics computed by the data job, rendered to Markdown.

python -m nextplay.data.card results/video_games/data_card.json docs/data_card_video_games.md
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import polars as pl

from nextplay.data.parse import BANNED_DETAIL_KEYS
from nextplay.data.split import WINDOWS, Rule, Split, iso


def _quantiles(values: pl.Series) -> dict[str, int]:
    if values.is_empty():
        return {"p50": 0, "p90": 0, "p99": 0}
    return {f"p{q}": int(values.quantile(q / 100, "lower") or 0) for q in (50, 90, 99)}


def low_volume_months(monthly: list[tuple[str, int]], ratio: float = 0.5, last: int = 24) -> list[list[Any]]:
    """Recent months whose volume is below `ratio` times the median of the 12 months before them."""
    flagged: list[list[Any]] = []
    for i in range(max(12, len(monthly) - last), len(monthly)):
        reference = sorted(n for _, n in monthly[i - 12 : i])
        median = reference[len(reference) // 2]
        if monthly[i][1] < ratio * median:
            flagged.append([monthly[i][0], monthly[i][1], median])
    return flagged


def build_card(
    source: dict[str, str],
    counts: dict[str, int],
    events: pl.DataFrame,
    items: pl.DataFrame,
    split: Split,
    tried: list[dict[str, Any]],
    rule: Rule,
    detail_keys: Counter[str],
    monthly: list[tuple[str, int]],
) -> dict[str, Any]:
    windows: dict[str, Any] = {}
    sources = items.select("item", "date_source")
    for w, (lo, hi) in split.bounds().items():
        rows = events.filter(pl.col("window") == w)
        entry: dict[str, Any] = {
            "start": iso(lo) if lo is not None else iso(int(rows["ts"].min())),  # type: ignore[arg-type]
            "end_exclusive": iso(hi),
            "events": rows.height,
            "users": rows["user"].n_unique(),
            "items": rows["item"].n_unique(),
        }
        if w > 0:
            evaluable = rows.filter(pl.col("prior") >= 1)
            cold = evaluable.filter(pl.col("first_ts") >= lo)
            fallback = cold.join(sources, on="item").filter(pl.col("date_source") == "first_event").height
            entry |= {
                "evaluable_events": evaluable.height,
                "evaluable_users": evaluable["user"].n_unique(),
                "cold_evaluable_events": cold.height,
                "cold_share": round(cold.height / max(evaluable.height, 1), 4),
                "cold_targets_dated_by_first_event": round(fallback / max(cold.height, 1), 4),
                "prior_events": _quantiles(evaluable["prior"]),
            }
        windows[WINDOWS[w]] = entry

    train = events.filter(pl.col("window") == 0)
    per_user = train.group_by("user").len()
    per_item = train.group_by("item").len()
    repeat_users = per_user.filter(pl.col("len") >= 2)
    core = train.filter(pl.col("in_core"))
    n_core_users, n_core_items = core["user"].n_unique(), core["item"].n_unique()
    val_prior = windows["val"]["prior_events"]
    return {
        "source": source,
        "rule": {**rule.__dict__, "window_months": list(rule.window_months)},
        "split": split.to_json(),
        "window_lengths_tried": tried,
        "counts": counts | {"events_after_end_dropped": counts["events_before_end_filter"] - events.height},
        "windows": windows,
        "train": {
            "events": train.height,
            "users": train["user"].n_unique(),
            "items": train["item"].n_unique(),
            "users_with_2plus_events": repeat_users.height,
            "events_of_users_with_2plus": int(repeat_users["len"].sum()),
            f"items_with_{rule.k_core}plus_events": per_item.filter(pl.col("len") >= rule.k_core).height,
        },
        "train_core": {
            "k": rule.k_core,
            "events": core.height,
            "users": n_core_users,
            "items": n_core_items,
            "density": round(core.height / max(n_core_users * n_core_items, 1), 7),
        },
        "slices": {"light_user_max_prior": max(1, val_prior["p50"]), "heavy_user_min_prior": max(2, val_prior["p90"])},
        "catalog": {
            "items": items.height,
            "items_with_events": events["item"].n_unique(),
            "items_with_listing_date": items.filter(pl.col("listed_at").is_not_null()).height,
            "items_never_available": items.filter(pl.col("available_at").is_null()).height,
            "with_store": items.filter(pl.col("store").str.len_chars() > 0).height,
            "with_categories": items.filter(pl.col("categories").str.len_chars() > 0).height,
            "text_chars": _quantiles(items["text"].str.len_chars()),
        },
        "detail_keys": [
            {"key": k, "items": n, "crawl_time": k.strip().lower() in BANNED_DETAIL_KEYS}
            for k, n in detail_keys.most_common(40)
        ],
        "low_volume_months": low_volume_months(monthly),
        "monthly_events": [[m, n] for m, n in monthly],
    }


def _cell(value: Any) -> str:
    if isinstance(value, dict):
        return " / ".join(f"{k} {v:,}" for k, v in value.items())
    return f"{value:,}" if isinstance(value, int) else str(value)


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def render(card: dict[str, Any]) -> str:
    s, c, w = card["split"], card["counts"], card["windows"]
    out = [
        f"# Data card: {card['source']['category']}",
        "",
        "Generated by `python -m nextplay.data.card` from `data_card.json`. Do not edit by hand.",
        "",
        f"Source: `{card['source']['repo']}` at revision `{card['source']['revision'][:7]}`.",
        "",
        "## Split",
        f"Evaluation windows of {s['months']} months each. Validation from {s['t1_date']}, test from {s['t2_date']}, "
        f"holdout from {s['t3_date']} to {s['end_date']} (exclusive). "
        + ("A partly crawled final month was dropped. " if s["dropped_partial_month"] else "")
        + (
            "The rule's size thresholds were met." if s["satisfied"] else "**The rule's size thresholds were NOT met.**"
        ),
        "",
    ]
    rows = []
    for name, e in w.items():
        if name == "train":
            rows.append([name, f"…–{e['end_exclusive']}", f"{e['events']:,}", f"{e['users']:,}", "", "", "", ""])
        else:
            p = e["prior_events"]
            rows.append(
                [
                    name,
                    f"{e['start']}–{e['end_exclusive']}",
                    f"{e['events']:,}",
                    f"{e['users']:,}",
                    f"{e['evaluable_events']:,}",
                    f"{e['cold_evaluable_events']:,}",
                    f"{e['cold_share']:.1%}",
                    f"{p['p50']} / {p['p90']} / {p['p99']}",
                ]
            )
    header = [
        "window",
        "dates",
        "events",
        "users",
        "evaluable events",
        "cold-item events",
        "cold share",
        "prior events p50/p90/p99",
    ]
    out += [_table(header, rows), ""]
    out += [
        "An event is evaluable if its user has at least one earlier event. An item is cold in a window if it has no "
        "events before the window starts.",
        "",
        "## Training data",
        f"Training window: {card['train']['events']:,} events, {card['train']['users']:,} users, "
        f"{card['train']['items']:,} items. Its {card['train_core']['k']}-core (computed on the training window only): "
        f"{card['train_core']['events']:,} events, {card['train_core']['users']:,} users, "
        f"{card['train_core']['items']:,} items, density {card['train_core']['density']}. "
        f"Users with at least 2 training events: {card['train']['users_with_2plus_events']:,} "
        f"({card['train']['events_of_users_with_2plus']:,} events).",
        "",
        "## Volume",
        "Recent months with fewer than half the events of the 12 months before them (likely an incomplete crawl):",
        "",
        _table(
            ["month", "events", "median of previous 12"],
            [[m, f"{n:,}", f"{r:,}"] for m, n, r in card["low_volume_months"]],
        )
        if card["low_volume_months"]
        else "None.",
        "",
        "## Cleaning",
        _table(["step", "rows"], [[k.replace("_", " "), f"{v:,}"] for k, v in c.items()]),
        "",
        "## Catalogue",
        _table(
            ["", "items"],
            [[k.replace("_", " "), _cell(v)] for k, v in card["catalog"].items()],
        ),
        "",
        "Items join the catalogue at their listing or release date, or at their first event when they have neither. "
        "Share of cold-item targets dated by their first event: "
        + ", ".join(f"{n} {e['cold_targets_dated_by_first_event']:.1%}" for n, e in w.items() if n != "train")
        + ".",
        "",
        "## Slices",
        f"Light users: at most {card['slices']['light_user_max_prior']} earlier events (validation median). "
        f"Heavy users: at least {card['slices']['heavy_user_min_prior']} (validation 90th percentile).",
        "",
        "## Leakage controls",
        "- Item fields crawled in 2023 (average rating, rating count, price, images, videos, bought-together) are "
        "never read.",
        "- From product details only the two date keys (date first available, release date) are read. Keys marked "
        "crawl-time below describe the item in 2023 and must never become features.",
        "- k-core filtering sees only the training window.",
        "- A user's history at an event holds only that user's strictly earlier events.",
        "",
        "## Product-details keys (top 40)",
        _table(
            ["key", "items", "crawl-time"],
            [[d["key"], f"{d['items']:,}", "yes" if d["crawl_time"] else ""] for d in card["detail_keys"]],
        ),
        "",
    ]
    return "\n".join(out)


def main() -> None:
    card = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
    Path(sys.argv[2]).write_text(render(card), encoding="utf-8")


if __name__ == "__main__":
    main()
