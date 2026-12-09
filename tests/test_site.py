import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script() -> Any:
    spec = importlib.util.spec_from_file_location("build_site", ROOT / "scripts" / "build_site.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_site"] = module
    spec.loader.exec_module(module)
    return module


site = load_script()


@pytest.fixture
def results(tmp_path: Path) -> Path:
    root = tmp_path / "results"
    (root / "video_games" / "ranker").mkdir(parents=True)
    (root / "video_games" / "ranker" / "summary_x.json").write_text(
        json.dumps({"slices": {"all": {"metrics": {"ndcg@10": {"mean": 0.0338}}}}, "flag": True, "list": [1, 2]})
    )
    (root / "video_games" / "split.json").write_text(json.dumps({"t1_date": "2022-03-01"}))
    return root


def page(body: str) -> str:
    return f"<html><body><script>var x = 0.1234;</script><p>{body}</p></body></html>"


def test_resolves_references(results: Path) -> None:
    ref = "video_games/ranker/summary_x.json:slices.all.metrics.ndcg@10.mean"
    assert site.resolve(ref, results) == 0.0338
    assert site.resolve("video_games/ranker/summary_x.json:list.1", results) == 2.0
    for bad in (
        ref + ".nope",
        "video_games/missing.json:a",
        "video_games/split.json:t1_date",
        "video_games/ranker/summary_x.json:flag",
    ):
        assert isinstance(site.resolve(bad, results), str)


def test_sourced_numbers_pass(results: Path) -> None:
    ref = "video_games/ranker/summary_x.json:slices.all.metrics.ndcg@10.mean"
    html = page(f'NDCG@10 is <span data-n="{ref}" data-fmt="f4">...</span> over 3 seeds, since 2022.')
    assert site.check_html(html, results, {}) == []


def test_typed_numbers_are_rejected(results: Path) -> None:
    for body in ("NDCG is 0.0338", "a gain of 12%", "1,234 events", "about 250 items"):
        assert site.check_html(page(body), results, {}), body
    assert site.check_html(page("top 200 items"), results, {"200": "x"}) == []


def test_bad_references_are_rejected(results: Path) -> None:
    html = page('<span data-n="video_games/ranker/summary_x.json:slices.nope" data-fmt="f4">0.1</span>')
    assert any("not found" in p for p in site.check_html(html, results, {}))
    html = page('<span data-n="video_games/split.json:t1_date" data-fmt="f4">x</span>')
    assert any("not a number" in p for p in site.check_html(html, results, {}))
    html = page('<span data-n="video_games/ranker/summary_x.json:list.0" data-fmt="bogus">x</span>')
    assert any("data-fmt" in p for p in site.check_html(html, results, {}))


def test_constants_must_appear_in_their_source(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("bootstrap with 10,000 resamples")
    assert site.check_constants({"10,000": "doc.md"}, tmp_path) == []
    assert site.check_constants({"99,000": "doc.md"}, tmp_path)
    assert site.check_constants({"1": "gone.md"}, tmp_path)


def test_gather_copies_and_marks_sections(results: Path, tmp_path: Path) -> None:
    out = tmp_path / "site"
    index = site.gather(out, results)
    assert "video_games/split.json" in index["files"]
    assert (out / "data" / "video_games" / "ranker" / "summary_x.json").exists()
    assert index["sections"]["test_verdicts"]["status"] == "pending"
    (results / "video_games" / "test").mkdir()
    (results / "video_games" / "test" / "verdicts.json").write_text("{}")
    assert site.gather(out, results)["sections"]["test_verdicts"]["status"] == "ready"


def test_real_site_is_clean() -> None:
    assert site.check_site() == []
