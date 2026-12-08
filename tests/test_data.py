import json
import random
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from nextplay.data.build import run
from nextplay.data.card import low_volume_months, render
from nextplay.data.checks import run_checks
from nextplay.data.parse import BANNED_META_FIELDS, parse_date, parse_meta, parse_reviews
from nextplay.data.split import (
    Rule,
    add_availability,
    annotate,
    assign_windows,
    choose_windows,
    kcore,
    mark_core,
    prepare,
    to_ms,
)

SMALL = Rule(window_months=(1, 2, 3), min_eval_events=20, min_cold_events=2, k_core=2)


def ms(y: int, m: int, d: int = 1) -> int:
    return to_ms(datetime(y, m, d, tzinfo=UTC))


def review(user: str, item: str, ts: int, rating: float = 5.0) -> bytes:
    return json.dumps({"user_id": user, "parent_asin": item, "timestamp": ts, "rating": rating, "text": "x"}).encode()


def meta(item: str, title: str = "Game", **extra: object) -> bytes:
    return json.dumps(
        {"parent_asin": item, "title": title, "store": "S", "categories": ["Video Games"], **extra}
    ).encode()


def synthetic(
    n_users: int = 300, n_items: int = 60, months: int = 24, seed: int = 0
) -> tuple[list[bytes], list[bytes]]:
    """Users who review several items each, with new items released over time."""
    rng = random.Random(seed)
    release = {
        f"I{i:03d}": ms(2020 + (i * months // n_items) // 12, 1 + (i * months // n_items) % 12) for i in range(n_items)
    }
    reviews = []
    for u in range(n_users):
        start = rng.randrange(0, months)
        for _ in range(rng.randint(2, 8)):
            m = min(months - 1, start + rng.randrange(0, 6))
            ts = ms(2020 + m // 12, 1 + m % 12, rng.randint(1, 28)) + rng.randrange(86_400_000)
            choices = [i for i, r in release.items() if r <= ts]
            if choices:
                reviews.append(review(f"U{u:04d}", rng.choice(choices), ts))
    metas = [
        meta(i, details={"Release date": datetime.fromtimestamp(r / 1000, UTC).strftime("%B %d, %Y")})
        for i, r in release.items()
    ]
    return reviews, metas


def pipeline(reviews: list[bytes], metas: list[bytes], rule: Rule = SMALL):  # type: ignore[no-untyped-def]
    items_raw, _ = parse_meta(metas)
    events, items, _, _ = prepare(parse_reviews(reviews), items_raw)
    events = annotate(events)
    split, _ = choose_windows(events, rule)
    events = mark_core(assign_windows(events, split), rule.k_core)
    return events, add_availability(items, events), split


def test_parse_date_formats_and_bounds() -> None:
    assert parse_date("March 9, 2015") == ms(2015, 3, 9)
    assert parse_date("Mar 9, 2015") == ms(2015, 3, 9)
    assert parse_date("2015-03-09") == ms(2015, 3, 9)
    assert parse_date("January 1, 1980") is None  # before e-commerce: a placeholder, not a date
    assert parse_date("soon") is None
    assert parse_date(None) is None


@pytest.mark.parametrize("as_string", [False, True])
def test_meta_never_reads_crawl_time_fields(as_string: bool) -> None:
    details = {
        "Best Sellers Rank": "#1 in Video Games",
        "Date First Available": "March 9, 2015",
        "Release date": "March 1, 2015",
    }
    line = meta(
        "A", average_rating=4.9, rating_number=12345, price=59.99, details=json.dumps(details) if as_string else details
    )
    items, keys = parse_meta([line])
    assert not set(items.columns) & BANNED_META_FIELDS
    assert items["listed_at"][0] == ms(2015, 3, 1)  # earliest of the two dates
    text = items["text"][0]
    assert "12345" not in text and "59.99" not in text and "Best Sellers" not in text
    assert keys["Best Sellers Rank"] == 1


def test_parse_reviews_types() -> None:
    table = parse_reviews([review("u", "i", 5, 4.0), b"", review("v", "j", 6)])
    assert table.height == 2
    assert table["rating"].to_list() == [4, 5]
    assert table["item_id"].to_list() == ["i", "j"]


def test_prepare_drops_unknown_items_untitled_items_and_repeats() -> None:
    items, _ = parse_meta([meta("A"), meta("B", title="")])
    reviews = parse_reviews([review("u", "A", 2), review("u", "A", 1), review("u", "B", 3), review("u", "Z", 4)])
    events, catalog, users, counts = prepare(reviews, items)
    assert catalog["item_id"].to_list() == ["A"]
    assert events["ts"].to_list() == [1]  # the earliest of the repeat pair stays
    assert counts["repeat_pairs_removed"] == 1
    assert counts["reviews_of_items_without_metadata"] == 2
    assert users.height == 1


def test_prior_counts_only_strictly_earlier_events() -> None:
    events = pl.DataFrame({"user": [0, 0, 0, 0, 1], "item": [0, 1, 2, 3, 0], "ts": [1, 2, 2, 3, 9]})
    out = annotate(events).sort("user", "item")
    assert out["prior"].to_list() == [0, 1, 1, 3, 0]  # same-timestamp events are not in each other's history
    assert out["first_ts"].to_list() == [1, 2, 2, 3, 1]


def test_kcore_reaches_fixpoint() -> None:
    # user 2 has 2 events, but one is on item 9, which only user 2 touches: dropping it leaves user 2 with 1
    pairs = pl.DataFrame({"user": [0, 0, 1, 1, 2, 2], "item": [0, 1, 0, 1, 0, 9]})
    core = kcore(pairs, 2)
    assert sorted(core["user"].unique().to_list()) == [0, 1]
    assert 9 not in core["item"].to_list()


def test_core_ignores_future_events() -> None:
    reviews, metas = synthetic()
    events, _, split = pipeline(reviews, metas)
    # extra future activity must not change which training events are in the core
    future = [review(f"U{u:04d}", "I000", split.t3 + 1000 + u) for u in range(50)]
    events_more, _, _ = pipeline(reviews + future, metas)
    core = events.filter(pl.col("in_core")).select("user", "item").sort("user", "item")
    core_more = events_more.filter(pl.col("in_core")).select("user", "item").sort("user", "item")
    assert core.equals(core_more)


def test_rule_picks_smallest_window_that_is_large_enough() -> None:
    reviews, metas = synthetic()
    items_raw, _ = parse_meta(metas)
    events, _, _, _ = prepare(parse_reviews(reviews), items_raw)
    events = annotate(events)
    split, tried = choose_windows(events, SMALL)
    assert split.satisfied
    assert split.months == next(t["months"] for t in tried if t["ok"])
    assert all(not t["ok"] for t in tried[:-1])
    assert split.t1 < split.t2 < split.t3 < split.end
    impossible, _ = choose_windows(events, Rule(window_months=(1,), min_eval_events=10**9))
    assert not impossible.satisfied


def test_partial_final_month_is_dropped() -> None:
    reviews, metas = synthetic()
    reviews.append(review("U0000", "I000", ms(2022, 1, 2)))  # one event in a new month: a partial crawl
    items_raw, _ = parse_meta(metas)
    events, _, _, _ = prepare(parse_reviews(reviews), items_raw)
    split, _ = choose_windows(annotate(events), SMALL)
    assert split.dropped_partial_month
    assert split.end == ms(2022, 1)


def test_availability_uses_listing_date_or_first_event() -> None:
    items = pl.DataFrame({"item": [0, 1, 2, 3], "listed_at": [5, None, 50, None]})
    events = pl.DataFrame({"item": [0, 1, 2], "ts": [10, 20, 30]})
    out = add_availability(items, events).sort("item")
    assert out["available_at"].to_list() == [5, 20, 30, None]
    assert out["date_source"].to_list() == ["listed", "first_event", "first_event", None]


def test_checks_pass_on_clean_data_and_catch_leaks() -> None:
    reviews, metas = synthetic()
    events, items, split = pipeline(reviews, metas)
    results = run_checks(events, items, split, SMALL)
    assert all(r["passed"] for r in results.values()), results

    mislabeled = events.with_columns(
        pl.when(pl.col("window") == 1).then(0).otherwise(pl.col("window")).cast(pl.Int8).alias("window")
    )
    assert not run_checks(mislabeled, items, split, SMALL)["events_inside_their_window"]["passed"]
    with_price = items.with_columns(pl.lit(9.99).alias("price"))
    assert not run_checks(events, with_price, split, SMALL)["crawl_time_fields_absent"]["passed"]
    core_in_val = events.with_columns((pl.col("in_core") | (pl.col("window") == 1)).alias("in_core"))
    assert not run_checks(core_in_val, items, split, SMALL)["kcore_uses_train_window_only"]["passed"]
    shifted = events.with_columns(pl.when(pl.col("prior") > 0).then(pl.col("prior") + 1).otherwise(0).alias("prior"))
    assert not run_checks(shifted, items, split, SMALL)["history_strictly_before_event"]["passed"]


def test_low_volume_months_flags_a_crawl_tail() -> None:
    monthly = [(f"2020-{m:02d}", 100) for m in range(1, 13)] + [("2021-01", 90), ("2021-02", 40)]
    assert low_volume_months(monthly) == [["2021-02", 40, 100]]


def test_build_end_to_end(tmp_path: Path) -> None:
    reviews, metas = synthetic()
    (tmp_path / "r.jsonl").write_bytes(b"\n".join(reviews))
    (tmp_path / "m.jsonl").write_bytes(b"\n".join(metas))
    assert run("Video_Games", tmp_path / "r.jsonl", tmp_path / "m.jsonl", tmp_path / "out", SMALL)
    card = json.loads((tmp_path / "out/data_card.json").read_text())
    manifest = json.loads((tmp_path / "out/manifest.json").read_text())
    assert manifest["events"]["rows"] == sum(w["events"] for w in card["windows"].values())
    assert Counter(pl.read_parquet(tmp_path / "out/data/events.parquet")["window"].to_list()).keys() == {0, 1, 2, 3}
    text = render(card)
    assert "# Data card: Video_Games" in text and "| holdout |" in text
