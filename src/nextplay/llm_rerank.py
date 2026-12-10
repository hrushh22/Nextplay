"""X2: can a small open instruct model rerank DCN-v2's 200 candidates better than DCN-v2 does?

    python -m nextplay.llm_rerank --out results

The model sees the user's last item titles and the 200 candidates (numbered, in a seeded shuffle) and returns its 10
best candidate numbers as a JSON list. Two prompts (zero-shot, few-shot) and two candidate orders (shuffle seeds 1 and
2) give 4 runs per user; the disagreement between the two orders measures position bias. The final list is the
model's top 10 (invalid or missing slots filled in DCN-v2 order), then the remaining candidates in DCN-v2 order, so a
target outside the 200 candidates is a miss (rank -1), as in the evaluation protocol. Few-shot demonstrations use only
events before the test cutoff and no test labels. Latency, tokens and GPU time come from the run itself; cost uses a
stated hourly price, which is an assumption and not a quote.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import polars as pl

from nextplay.baselines import SLICES
from nextplay.eval.metrics import METRICS
from nextplay.eval.protocol import Data, Ints, load_data, popularity_order
from nextplay.eval.report import compare, summarize, write_ranks
from nextplay.eval.stats import RESAMPLES

MODEL = "Qwen/Qwen3-4B-Instruct-2507"  # Apache-2.0; 4B parameters is ~8 GB in fp16, so a T4 holds it with KV cache
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"  # model repo commit of 2025-09-17: reruns get the same weights
PROMPTS = ("zero", "few")
ORDERS = (1, 2)  # shuffle seeds
CANDIDATES = 200
TOP = 10
HISTORY_ITEMS = 10
TITLE_WORDS = 12
DEMOS = 3
DEMO_CANDIDATES = 20
DEMO_SEED = 7
MAX_NEW_TOKENS = 80
MAX_MODEL_LEN = 12_288
CHUNK = 64
PROBE = 16  # requests timed one at a time for unloaded latency
T4_USD_PER_HOUR = 0.35  # assumption, not a quote
TEST_WINDOW = 2


# ---- prompts -------------------------------------------------------------------------------------------------------


def clip(title: str | None, words: int = TITLE_WORDS) -> str:
    parts = (title or "").split()
    if not parts:
        return "(untitled)"
    return " ".join(parts[:words]) + (" ..." if len(parts) > words else "")


def shuffled(candidates: Ints, seed: int, user: int) -> Ints:
    """The candidates in a fixed shuffle per (order seed, user)."""
    return np.asarray(candidates)[np.random.default_rng([seed, int(user)]).permutation(len(candidates))]


def block(history: Sequence[str], candidates: Sequence[str]) -> str:
    seen = "\n".join(f"- {t}" for t in history)
    options = "\n".join(f"{i}. {t}" for i, t in enumerate(candidates, 1))
    return f"Items the user bought or reviewed (oldest first, newest last):\n{seen}\n\nCandidates:\n{options}"


def system_prompt(n: int, top: int = TOP) -> str:
    return (
        "You are a product recommender. Given a user's recent items and a numbered list of candidate items, pick the "
        f"{top} candidates the user is most likely to interact with next, best first. Answer with only a JSON list of "
        f"{top} distinct candidate numbers between 1 and {n}, for example [5, 2, 9]. No other text."
    )


@dataclass
class Demo:
    history: list[int]
    candidates: list[int]  # shuffled
    answer: list[int]  # 1-based positions: the true next item first, then the most popular candidates


def make_demos(
    data: Data, cutoff: int, n: int = DEMOS, seed: int = DEMO_SEED, size: int = DEMO_CANDIDATES, top: int = TOP
) -> list[Demo]:
    """Demonstrations from events strictly before `cutoff` only. For each sampled user the history minus its last
    item is the input and the last item is the answer, hidden among popular pre-cutoff items the user has not seen."""
    popular = popularity_order(data, cutoff)
    rank = {int(i): r for r, i in enumerate(popular)}
    before = data.ts < cutoff
    counts = np.bincount(data.user[before], minlength=data.n_users)
    eligible = np.flatnonzero(counts >= 4)
    rng = np.random.default_rng(seed)
    demos: list[Demo] = []
    for user in rng.permutation(eligible):
        start = data.user_start[user]
        items = data.item[start : start + counts[user]]  # events are sorted by (user, ts), so these are the earliest
        *history, answer = (int(i) for i in items[-(HISTORY_ITEMS + 1) :])
        if answer not in rank:
            continue
        seen = set(history) | {answer}
        decoys = [int(i) for i in popular[: 4 * size] if int(i) not in seen][: size - 1]
        if len(decoys) < size - 1:
            continue
        pool = np.array([answer, *decoys])
        order = np.random.default_rng([seed, int(user)]).permutation(size)
        shown = [int(i) for i in pool[order]]
        hits = [shown.index(answer) + 1] + [shown.index(i) + 1 for i in decoys[: top - 1]]
        demos.append(Demo(history, shown, hits))
        if len(demos) == n:
            break
    return demos


def build_messages(
    titles: dict[int, str], history: Sequence[int], candidates: Sequence[int], demos: Sequence[Demo] = ()
) -> list[dict[str, str]]:
    """Chat messages. Few-shot demonstrations are earlier user/assistant turns."""

    def render(h: Sequence[int], c: Sequence[int]) -> str:
        return block([clip(titles.get(int(i))) for i in h[-HISTORY_ITEMS:]], [clip(titles.get(int(i))) for i in c])

    messages = [{"role": "system", "content": system_prompt(len(candidates))}]
    for demo in demos:
        messages.append({"role": "user", "content": render(demo.history, demo.candidates)})
        messages.append({"role": "assistant", "content": json.dumps(demo.answer)})
    messages.append({"role": "user", "content": render(history, candidates)})
    return messages


# ---- parsing and ranking -------------------------------------------------------------------------------------------

LIST = re.compile(r"\[[^\[\]]*\]")


@dataclass
class Parsed:
    numbers: list[int]  # distinct in-range numbers kept, in the model's order, at most TOP
    valid: bool  # the output held a JSON list of TOP distinct in-range integers
    parsed: bool  # a JSON list was found at all


def parse_output(text: str, n: int = CANDIDATES, top: int = TOP) -> Parsed:
    """First JSON list in the text. Slots that are not distinct in-range integers are dropped (and refilled later)."""
    for match in LIST.finditer(text or ""):
        try:
            raw = json.loads(match.group(0))
        except ValueError:
            continue
        if not isinstance(raw, list):
            continue
        kept: list[int] = []
        for value in raw:
            if type(value) is int and 1 <= value <= n and value not in kept:
                kept.append(value)
        kept = kept[:top]
        return Parsed(kept, len(raw) == top and len(kept) == top, True)
    return Parsed([], False, False)


def final_order(shown: Ints, dcn_order: Ints, numbers: Sequence[int], top: int = TOP) -> tuple[Ints, int]:
    """The LLM's picks first, then DCN-v2 order for the rest. Returns (ordered candidates, filled top-10 slots)."""
    picked = [int(shown[n - 1]) for n in numbers[:top]]
    filled = top - len(picked)
    rest = [int(i) for i in dcn_order if int(i) not in set(picked)]
    return np.array(picked + rest, dtype=np.int64), filled


def rank_of(order: Ints, target: int) -> int:
    hit = np.flatnonzero(order == target)
    return int(hit[0]) if len(hit) else -1


def dcn_order(candidates: Ints, scores: Sequence[float]) -> Ints:
    return np.asarray(candidates)[np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")]


# ---- engines -------------------------------------------------------------------------------------------------------


@dataclass
class Batch:
    texts: list[str]
    tokens_in: list[int]
    tokens_out: list[int]
    seconds: float  # wall time of the whole batch
    probe_seconds: list[float] = field(default_factory=list)  # requests run alone, in order


class Engine(Protocol):
    name: str
    gpus: int

    def generate(self, requests: list[list[dict[str, str]]]) -> Batch: ...


def _worker(gpu: int, model: str, revision: str, requests: list[Any], probe: int, queue: Any) -> None:
    """One process per GPU, so each process sees a single device. Tries vLLM, then falls back to transformers."""
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision)
    prompts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in requests]
    ids = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
    note = ""
    try:
        from vllm import LLM, SamplingParams  # type: ignore[import-not-found,unused-ignore]

        llm = LLM(model, revision=revision, dtype="float16", max_model_len=MAX_MODEL_LEN, enforce_eager=True)
        params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)

        def run(batch: list[str]) -> tuple[list[str], list[int]]:
            outs = llm.generate(batch, params, use_tqdm=False)
            return [o.outputs[0].text for o in outs], [len(o.outputs[0].token_ids) for o in outs]

        engine = "vllm"
    except Exception as error:  # noqa: BLE001 - any start-up failure on this GPU means the fallback
        import torch
        from transformers import AutoModelForCausalLM

        note = f"vllm failed: {type(error).__name__}: {str(error)[:200]}"
        lm = AutoModelForCausalLM.from_pretrained(model, revision=revision, torch_dtype=torch.float16).to("cuda")
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token

        def run(batch: list[str]) -> tuple[list[str], list[int]]:
            texts: list[str] = []
            counts: list[int] = []
            for s in range(0, len(batch), 4):
                enc = tok(batch[s : s + 4], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                with torch.no_grad():
                    out = lm.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                new = out[:, enc["input_ids"].shape[1] :]
                texts += tok.batch_decode(new, skip_special_tokens=True)
                counts += [int((row != tok.pad_token_id).sum()) for row in new]
            return texts, counts

        engine = "transformers"
    probes = []
    for p in prompts[:probe]:
        started = time.time()
        run([p])
        probes.append(time.time() - started)
    started = time.time()
    texts: list[str] = []
    counts: list[int] = []
    for s in range(0, len(prompts), CHUNK):
        t, c = run(prompts[s : s + CHUNK])
        texts += t
        counts += c
    queue.put((gpu, engine, note, texts, [len(i) for i in ids], counts, time.time() - started, probes))


class GpuEngine:
    """One engine per visible GPU, each on its own shard of the requests."""

    def __init__(self, model: str, revision: str, gpus: int) -> None:
        self.model, self.revision, self.gpus, self.name = model, revision, gpus, "unknown"
        self.notes: list[str] = []

    def generate(self, requests: list[list[dict[str, str]]]) -> Batch:
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        shards = [list(range(g, len(requests), self.gpus)) for g in range(self.gpus)]
        procs = [
            ctx.Process(
                target=_worker,
                args=(g, self.model, self.revision, [requests[i] for i in shards[g]], PROBE if g == 0 else 0, queue),
            )
            for g in range(self.gpus)
        ]
        for p in procs:
            p.start()
        results = {r[0]: r for r in (queue.get() for _ in procs)}
        for p in procs:
            p.join()
        n = len(requests)
        texts, tin, tout = [""] * n, [0] * n, [0] * n
        for g, (_, _, _, t, i, o, _, _) in results.items():
            for k, idx in enumerate(shards[g]):
                texts[idx], tin[idx], tout[idx] = t[k], i[k], o[k]
        engines = {r[1] for r in results.values()}
        self.name = engines.pop() if len(engines) == 1 else "mixed"
        self.notes = [r[2] for r in results.values() if r[2]]
        return Batch(texts, tin, tout, max(r[6] for r in results.values()), results[0][7])


# ---- the experiment ------------------------------------------------------------------------------------------------


@dataclass
class Run:
    prompt: str
    order: int
    ranks: pl.DataFrame
    tops: list[list[int]]  # final top-10 items per user
    valid: np.ndarray
    parsed: np.ndarray
    filled: np.ndarray
    tokens_in: np.ndarray
    tokens_out: np.ndarray


def rerank(
    engine: Engine,
    cand: pl.DataFrame,
    titles: dict[int, str],
    demos: Sequence[Demo],
    prompts: Sequence[str] = PROMPTS,
    orders: Sequence[int] = ORDERS,
) -> tuple[list[Run], Batch]:
    """Build every request, run them as one batch, and turn the outputs into final rankings."""
    rows = cand.to_dicts()
    plan = [(p, o) for p in prompts for o in orders]
    requests: list[list[dict[str, str]]] = []
    shown: dict[tuple[str, int], list[Ints]] = {}
    for p, o in plan:
        shown[p, o] = [shuffled(np.asarray(r["candidates"]), o, r["user"]) for r in rows]
        for r, order in zip(rows, shown[p, o], strict=True):
            requests.append(build_messages(titles, r["history"], order.tolist(), demos if p == "few" else ()))
    batch = engine.generate(requests)
    runs = []
    for k, (p, o) in enumerate(plan):
        sl = slice(k * len(rows), (k + 1) * len(rows))
        ranks, tops, valid, parsed, filled = [], [], [], [], []
        for r, order, text in zip(rows, shown[p, o], batch.texts[sl], strict=True):
            out = parse_output(text, len(order))
            final, fill = final_order(order, dcn_order(np.asarray(r["candidates"]), r["dcn_scores"]), out.numbers)
            ranks.append(rank_of(final, int(r["target"])))
            tops.append(final[:TOP].tolist())
            valid.append(out.valid)
            parsed.append(out.parsed)
            filled.append(fill)
        runs.append(
            Run(
                p,
                o,
                ranks_frame(cand, ranks),
                tops,
                np.array(valid),
                np.array(parsed),
                np.array(filled),
                np.array(batch.tokens_in[sl]),
                np.array(batch.tokens_out[sl]),
            )
        )
    return runs, batch


def ranks_frame(cand: pl.DataFrame, ranks: Sequence[int]) -> pl.DataFrame:
    """Same layout as eval.report.ranks_table."""
    return pl.DataFrame(
        {
            "user": cand["user"].to_numpy().astype(np.int64),
            "prior": cand["prior"].to_numpy().astype(np.int64),
            "cold": cand["cold"].to_numpy(),
            "rank": np.asarray(ranks, dtype=np.int64),
        }
    )


def dcn_ranks(cand: pl.DataFrame) -> pl.DataFrame:
    ranks = [
        rank_of(dcn_order(np.asarray(r["candidates"]), r["dcn_scores"]), int(r["target"])) for r in cand.to_dicts()
    ]
    return ranks_frame(cand, ranks)


def agreement(a: Run, b: Run) -> dict[str, float]:
    """Position bias: how much the answer moves when only the candidate order changes."""
    overlap = [len(set(x) & set(y)) / TOP for x, y in zip(a.tops, b.tops, strict=True)]
    changed = [x[0] != y[0] for x, y in zip(a.tops, b.tops, strict=True)]
    return {"overlap@10": float(np.mean(overlap)), "top1_changed": float(np.mean(changed))}


def percentile(values: Sequence[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if len(values) else None


def summary(
    runs: Sequence[Run], dcn: pl.DataFrame, batch: Batch, gpus: int, price: float, resamples: int
) -> dict[str, Any]:
    requests = len(batch.texts)
    gpu_seconds = batch.seconds * gpus
    per_1000 = gpu_seconds / max(requests, 1) * 1000
    out: dict[str, Any] = {
        "dcn": summarize(dcn, resamples=resamples, **SLICES),
        "runs": {},
        "latency_seconds": {
            "unloaded_p50": percentile(batch.probe_seconds, 50),
            "unloaded_p95": percentile(batch.probe_seconds, 95),
            "unloaded_requests": len(batch.probe_seconds),
            "note": "requests timed one at a time on one GPU; batched throughput is in gpu_seconds_per_1000",
        },
        "tokens": {
            "in_per_request": float(np.mean(batch.tokens_in)),
            "out_per_request": float(np.mean(batch.tokens_out)),
        },
        "wall_seconds": batch.seconds,
        "gpus": gpus,
        "gpu_seconds_per_1000": per_1000,
        "cost_per_1000_usd": per_1000 / 3600 * price,
        "t4_usd_per_hour": price,
        "t4_price_note": "assumed hourly price, not a quote",
        "dcn_cpu_latency": "not measurable from the candidate file (scores only); see the serving benchmark",
    }
    for run in runs:
        name = f"{run.prompt}_{run.order}"
        out["runs"][name] = {
            "slices": summarize(run.ranks, resamples=resamples, **SLICES),
            "vs_dcn": compare(run.ranks, dcn, resamples=resamples, **SLICES),
            "valid_rate": float(run.valid.mean()),
            "parsed_rate": float(run.parsed.mean()),
            "fill_rate": float(run.filled.sum() / (TOP * len(run.filled))),
            "tokens_in": float(run.tokens_in.mean()),
            "tokens_out": float(run.tokens_out.mean()),
        }
    for p in sorted({r.prompt for r in runs}):
        pair = [r for r in runs if r.prompt == p]
        if len(pair) == 2:
            out["runs"][f"{p}_position_bias"] = agreement(pair[0], pair[1])
    out["metrics"] = list(METRICS)
    return out


def resolve_revision(model: str, revision: str) -> str:
    """The commit hash behind `revision`, from the local Hugging Face snapshot (downloaded once here)."""
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found,unused-ignore]

    path = snapshot_download(model, revision=revision, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    return Path(path).name


def load_titles(items: pl.DataFrame) -> dict[int, str]:
    return dict(zip(items["item"].to_list(), items["title"].to_list(), strict=True))


def run(
    engine: Engine,
    cand: pl.DataFrame,
    items: pl.DataFrame,
    data: Data,
    cutoff: int,
    out: Path,
    prompts: Sequence[str],
    orders: Sequence[int],
    price: float,
    resamples: int,
    meta: dict[str, Any],
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    demos = make_demos(data, cutoff) if "few" in prompts else []
    runs, batch = rerank(engine, cand, load_titles(items), demos, prompts, orders)
    dcn = dcn_ranks(cand)
    write_ranks(out / "ranks_dcn_sample.parquet", dcn)
    for r in runs:
        write_ranks(out / f"ranks_llm_{r.prompt}_{r.order}.parquet", r.ranks)
    result = summary(runs, dcn, batch, engine.gpus, price, resamples) | meta
    result |= {"engine": engine.name, "users": cand.height, "demos": len(demos)}
    result["engine_notes"] = list(getattr(engine, "notes", []))
    (out / "summary_llm.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", type=Path, help="llm_candidates.parquet (found if omitted)")
    ap.add_argument("--data", type=Path, help="folder with events/items parquet (found if omitted)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prompts", nargs="+", choices=PROMPTS, default=list(PROMPTS))
    ap.add_argument("--orders", nargs="+", type=int, default=list(ORDERS))
    ap.add_argument("--max-users", type=int, help="smoke runs")
    ap.add_argument("--gpus", type=int, default=2)
    ap.add_argument("--t4-usd-per-hour", type=float, default=T4_USD_PER_HOUR)
    ap.add_argument("--resamples", type=int, default=RESAMPLES)
    args = ap.parse_args()
    inputs = Path("/kaggle/input")
    folder = args.data or next(inputs.rglob("events.parquet")).parent
    split = json.loads((folder.parent / "split.json").read_text(encoding="utf-8"))
    data = load_data(folder, split)
    cand = pl.read_parquet(args.candidates or next(inputs.rglob("llm_candidates.parquet")))
    if args.max_users:
        cand = cand.head(args.max_users)
    revision = resolve_revision(MODEL, REVISION)
    meta = {
        "model": MODEL,
        "revision": revision,
        "prompts": args.prompts,
        "orders": args.orders,
        "code_commit": os.environ.get("NEXTPLAY_COMMIT", "local"),
    }
    result = run(
        GpuEngine(MODEL, revision, args.gpus),
        cand,
        pl.read_parquet(folder / "items.parquet"),
        data,
        data.bounds[TEST_WINDOW][0],
        args.out,
        args.prompts,
        args.orders,
        args.t4_usd_per_hour,
        args.resamples,
        meta,
    )
    print(json.dumps({k: v for k, v in result.items() if k in ("engine", "wall_seconds", "cost_per_1000_usd")}))


if __name__ == "__main__":
    main()
