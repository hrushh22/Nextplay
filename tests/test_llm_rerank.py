import json
from pathlib import Path

import numpy as np
import polars as pl
from test_eval import make_data

from nextplay import llm_rerank as lr
from nextplay.eval.metrics import per_event
from nextplay.eval.report import compare
from nextplay.llm_rerank import Batch, Demo


def candidates(n_users: int = 6, n: int = 200) -> pl.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for u in range(n_users):
        cands = rng.permutation(1000)[:n]
        rows.append(
            {
                "user": u,
                "row": u,
                "target": int(cands[u * 7 % n]) if u % 5 else 5000,  # every fifth target is outside the candidates
                "candidates": cands.tolist(),
                "dcn_scores": rng.normal(size=n).tolist(),
                "history": rng.integers(0, 1000, 20).tolist(),
                "prior": 20,
                "cold": bool(u % 2),
            }
        )
    return pl.DataFrame(rows)


TITLES = {i: f"item {i} " + "word " * 20 for i in range(1000)}


class FakeEngine:
    name = "fake"
    gpus = 2

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.seen: list[list[dict[str, str]]] = []

    def generate(self, requests: list[list[dict[str, str]]]) -> Batch:
        self.seen = requests
        n = len(requests)
        return Batch([self.texts[i % len(self.texts)] for i in range(n)], [100] * n, [10] * n, 4.0, [0.5, 1.5])


def test_prompt_zero_shot() -> None:
    cand = list(range(200))
    msgs = lr.build_messages(TITLES, list(range(30)), cand)
    assert [m["role"] for m in msgs] == ["system", "user"]
    user = msgs[1]["content"]
    assert user.count("\n- ") == lr.HISTORY_ITEMS  # newest 10 only
    assert "- item 29" in user and "- item 19 " not in user
    assert "\n1. item 0 " in user and "\n200. item 199 " in user
    assert "..." in user  # titles are cut to 12 words
    assert "1 and 200" in msgs[0]["content"]


def test_prompt_few_shot_turns() -> None:
    demo = Demo([1, 2], [5, 6, 7], [2, 1, 3])
    msgs = lr.build_messages(TITLES, [1], [3, 4], [demo, demo])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"]) == [2, 1, 3]


def test_shuffle_is_seeded() -> None:
    c = np.arange(200)
    assert np.array_equal(lr.shuffled(c, 1, 3), lr.shuffled(c, 1, 3))
    assert not np.array_equal(lr.shuffled(c, 1, 3), lr.shuffled(c, 2, 3))
    assert sorted(lr.shuffled(c, 1, 3)) == list(range(200))


def test_demos_use_only_pre_cutoff_events() -> None:
    data = make_data()
    cutoff = data.bounds[2][0]
    demos = lr.make_demos(data, cutoff, n=3)
    assert len(demos) == 3
    before = set(data.item[data.ts < cutoff].tolist())
    for d in demos:
        assert len(d.candidates) == lr.DEMO_CANDIDATES and len(set(d.candidates)) == lr.DEMO_CANDIDATES
        assert set(d.candidates) <= before and set(d.history) <= before
        assert not set(d.history) & set(d.candidates)  # decoys are unseen by the user
        assert len(d.answer) == lr.TOP and len(set(d.answer)) == lr.TOP
    assert demos == lr.make_demos(data, cutoff, n=3)
    # the answer is the user's last pre-cutoff item
    for d in demos:
        answer = d.candidates[d.answer[0] - 1]
        users = np.unique(data.user[(data.item == answer) & (data.ts < cutoff)])
        assert len(users)


def test_parse_valid_and_invalid() -> None:
    ok = lr.parse_output("[3, 1, 2, 4, 5, 6, 7, 8, 9, 10]")
    assert ok.valid and ok.numbers == [3, 1, 2, 4, 5, 6, 7, 8, 9, 10]
    wrapped = lr.parse_output("Sure: ```json\n[3, 1, 2, 4, 5, 6, 7, 8, 9, 10]\n```")
    assert wrapped.valid
    dup = lr.parse_output('[3, 3, 1, 201, 0, "a", 2.5, 7]')
    assert not dup.valid and dup.parsed and dup.numbers == [3, 1, 7]
    short = lr.parse_output("[4, 2]")
    assert not short.valid and short.numbers == [4, 2]
    junk = lr.parse_output("I cannot do that")
    assert not junk.parsed and junk.numbers == []
    assert lr.parse_output("").numbers == []
    assert lr.parse_output("[1, 2,", 200).numbers == []
    assert lr.parse_output('{"a": 1} [7]').numbers == [7]


def test_fill_and_ranks() -> None:
    shown = np.array([50, 40, 30, 20, 10, 60, 70, 80, 90, 100, 110, 120])
    dcn = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
    final, filled = lr.final_order(shown, dcn, [2, 1])  # picks 40 and 50
    assert filled == 8
    assert final[:2].tolist() == [40, 50] and final[2:].tolist() == [10, 20, 30, 60, 70, 80, 90, 100, 110, 120]
    assert len(final) == len(dcn) and len(set(final.tolist())) == len(dcn)
    assert lr.rank_of(final, 40) == 0 and lr.rank_of(final, 10) == 2 and lr.rank_of(final, 999) == -1
    full, none = lr.final_order(shown, dcn, list(range(1, 11)))
    assert none == 0 and full[0] == 50 and len(full) == 12
    assert lr.dcn_order(np.array([5, 6, 7]), [0.1, 0.9, 0.5]).tolist() == [6, 7, 5]


def test_end_to_end_with_fake_engine(tmp_path: Path) -> None:
    data = make_data()
    cand = candidates()
    items = pl.DataFrame({"item": list(range(1000)), "title": [TITLES[i] for i in range(1000)]})
    engine = FakeEngine(["[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]", "[1, 1, 999]", "nonsense"])
    result = lr.run(engine, cand, items, data, data.bounds[2][0], tmp_path, lr.PROMPTS, lr.ORDERS, 0.35, 50, {"m": 1})
    assert len(engine.seen) == 6 * 4
    assert len(engine.seen[-1]) == 2 + 2 * 3 and len(engine.seen[0]) == 2
    for name in ("zero_1", "zero_2", "few_1", "few_2"):
        table = pl.read_parquet(tmp_path / f"ranks_llm_{name}.parquet")
        assert table.columns == ["user", "prior", "cold", "rank"] and table.height == 6
        assert name in result["runs"]
    dcn = pl.read_parquet(tmp_path / "ranks_dcn_sample.parquet")
    assert dcn.columns == ["user", "prior", "cold", "rank"]
    assert (dcn["rank"].to_numpy()[::5] == -1).all()  # outside-candidate targets are misses
    llm = pl.read_parquet(tmp_path / "ranks_llm_zero_1.parquet")
    assert (
        compare(llm, dcn, 2, 8, 20)["all"]["ndcg@10"]["diff"]
        == result["runs"]["zero_1"]["vs_dcn"]["all"]["ndcg@10"]["diff"]
    )
    assert per_event(dcn["rank"].to_numpy()).shape == (6, 5)
    saved = json.loads((tmp_path / "summary_llm.json").read_text())
    assert saved["engine"] == "fake" and saved["m"] == 1 and saved["demos"] == 3
    assert saved["gpu_seconds_per_1000"] == 4.0 * 2 / 24 * 1000
    assert abs(saved["cost_per_1000_usd"] - saved["gpu_seconds_per_1000"] / 3600 * 0.35) < 1e-12
    assert saved["latency_seconds"]["unloaded_p50"] == 1.0
    # the fake answers are the same for every order only by index, so position bias is defined and in range
    assert 0 <= saved["runs"]["zero_position_bias"]["overlap@10"] <= 1
    assert abs(saved["runs"]["zero_1"]["valid_rate"] - 1 / 3) < 0.35
    assert saved["runs"]["zero_1"]["fill_rate"] > 0


def test_main_smoke_prompts_only_zero(tmp_path: Path) -> None:
    data = make_data()
    cand = candidates(4)
    items = pl.DataFrame({"item": list(range(1000)), "title": [TITLES[i] for i in range(1000)]})
    engine = FakeEngine(["[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]"])
    result = lr.run(engine, cand, items, data, data.bounds[2][0], tmp_path, ["zero"], [1], 0.35, 20, {})
    assert list(result["runs"]) == ["zero_1"] and result["demos"] == 0
    assert result["runs"]["zero_1"]["valid_rate"] == 1.0 and result["runs"]["zero_1"]["fill_rate"] == 0.0
