import importlib.util
import io
import json
import tarfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def load(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


remote = load("remote_job")
kaggle = load("kaggle_job")


def test_module_args_use_the_remote_layout_and_keep_the_kaggle_arguments() -> None:
    llm = remote.module_args("llm", kaggle.STEPS["llm"], "/inputs", "/work/llm")
    assert llm[:3] == ["nextplay.llm_rerank", "--out", "/work/llm"]
    assert llm[llm.index("--data") + 1] == "/inputs/data-video-games/data"
    assert llm[llm.index("--candidates") + 1] == "/inputs/llm_candidates.parquet"
    assert llm[llm.index("--gpus") + 1] == "2"  # one vLLM engine per GPU, as the Kaggle plan
    two = remote.module_args("scale-twotower", kaggle.STEPS["scale-twotower"], "/in", "/w")
    assert two[:6] == ["nextplay.scale", "--out", "/w", "twotower", "--base", "--epochs"]
    assert two[two.index("--text") + 1] == "/w/item_text.npy"
    assert two[two.index("--baselines") + 1] == "/in/baselines-electronics"
    assert remote.module_args("scale-ann", kaggle.STEPS["scale-ann"], "/in", "/w")[-2:] == ["--vectors", "/w"]
    ranker = remote.module_args("scale-ranker", kaggle.STEPS["scale-ranker"], "/in", "/w")
    assert ranker[ranker.index("--retrieval") + 1] == "/w"
    assert "--data" in remote.module_args("scale-embed", kaggle.STEPS["scale-embed"], "/in", "/w")


def test_every_remote_step_is_a_kaggle_step_with_a_results_folder() -> None:
    for step in remote.STEPS:
        assert step in kaggle.STEPS
        assert remote.results_dir(step, kaggle.STEPS[step]).is_relative_to(ROOT / "results")


def test_only_small_result_files_come_back() -> None:
    names = ["summary_twotower.json", "ranks_twotower_s0.parquet", "item_text.npy", "twotower_s0.pt", "ann.json",
             "item_vectors.npy", "llm_candidates.parquet", "x/summary_a.json", "job.log"]  # fmt: skip
    assert remote.select_results(names) == ["ann.json", "ranks_twotower_s0.parquet", "summary_twotower.json",
                                            "x/summary_a.json"]  # fmt: skip


def test_the_code_bundle_is_src_at_the_commit_and_nothing_else() -> None:
    bundle = remote.pack_code("HEAD")
    with tarfile.open(fileobj=io.BytesIO(bundle)) as tar:
        names = tar.getnames()
    assert "src/nextplay/llm_rerank.py" in names and "src/nextplay/scale.py" in names
    assert all(n == "src" or n.startswith("src/") for n in names)  # no results, secrets or candidates


def test_pins_follow_the_lock_and_leave_unlocked_packages_alone() -> None:
    got = remote.pins(["polars", "torch", "vllm==0.10.2", "transformers"])
    assert got[0].startswith("polars==") and got[1].startswith("torch==") and "+" not in got[1]
    assert got[2:] == ["vllm==0.10.2", "transformers"]


def test_run_file_keeps_one_entry_per_step(tmp_path: Path) -> None:
    started = datetime(2026, 12, 9, 12, 0)
    first = remote.run_record("scale-embed", "modal", "abc", started, 1.234, ["m"], "L4", 1, {})
    again = remote.run_record("scale-embed", "modal", "abc", started, 2.0, ["m"], "L4", 1, {})
    other = remote.run_record("scale-ann", "modal", "abc", started, 0.5, ["m"], None, 0, {})
    for record in (first, other, again):
        remote.write_run_file(tmp_path, "modal", "abc", record)
    saved = json.loads((tmp_path / "remote_run.json").read_text())
    assert saved["provider"] == "modal" and saved["code_commit"] == "abc"
    assert {s["step"]: s["hours"] for s in saved["steps"]} == {"scale-embed": 2.0, "scale-ann": 0.5}
    assert [s for s in saved["steps"] if s["step"] == "scale-ann"][0]["gpu"] == "none (CPU)"
    assert saved["steps"][-1]["estimated_usd"] == 1.6


def test_env_file_reading_never_needs_the_values_in_output(tmp_path: Path) -> None:
    path = tmp_path / "x.env"
    path.write_text("# c\nexport A=1\nB='two'\n\nC = three=3\n")
    assert remote.read_env_file(path) == {"A": "1", "B": "two", "C": "three=3"}


def test_execute_runs_a_module_from_the_bundle_and_reports(tmp_path: Path) -> None:
    code = (
        b"import os, json, sys\nopen(sys.argv[2] + '/r.json', 'w').write(json.dumps(os.environ['NEXTPLAY_COMMIT']))\n"
    )
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        info = tarfile.TarInfo("src/fakejob.py")
        info.size = len(code)
        tar.addfile(info, io.BytesIO(code))
    out = tmp_path / "out"
    result = remote.execute(
        buf.getvalue(), ["fakejob", "--out", str(out)], "c0ffee", str(out), 0.01, str(tmp_path / "log")
    )
    assert result["exit"] == 0 and result["files"] == ["r.json"]
    assert json.loads((out / "r.json").read_text()) == "c0ffee"
    bad = remote.execute(buf.getvalue(), ["nosuchmodule"], "c0ffee", str(out), 0.01, str(tmp_path / "log"))
    assert bad["exit"] != 0


def test_lightning_steps_file_has_placeholders_and_time_limits() -> None:
    steps = ["scale-embed", "scale-twotower", "scale-ann", "scale-ranker"]
    rows = [line.split("\t") for line in remote.steps_file(kaggle, steps).splitlines()]
    assert [r[0] for r in rows] == steps
    assert all(float(r[1]) <= float(r[2]) + 0.1 and float(r[1]) < 3.5 for r in rows)  # each fits one 4 h session
    assert "--data @IN@/data-electronics/data" in rows[0][3] and "--out @OUT@" in rows[0][3]
    assert "--vectors @OUT@" in rows[2][3]


def test_import_lightning_writes_results_and_run_record(tmp_path: Path, monkeypatch: Any) -> None:
    downloaded = tmp_path / "dl"
    downloaded.mkdir()
    (downloaded / "ann.json").write_text("{}")
    (downloaded / "ranks_x.parquet").write_bytes(b"x")
    (downloaded / "tail-scale-ann.log").write_text("log")
    (downloaded / "versions-scale-ann.txt").write_text("numpy==2.5.5\nFaiss-cpu==1.16.1\n")
    run = {
        "step": "scale-ann",
        "exit": 0,
        "seconds": 7200,
        "started": 1.8e9,
        "gpu": "Tesla T4",
        "args": "nextplay.scale ann",
    }
    (downloaded / "run-scale-ann.json").write_text(json.dumps(run))
    monkeypatch.setattr(remote, "ROOT", tmp_path)
    assert remote.import_lightning(downloaded, kaggle, "abc") == ["scale-ann"]
    dest = tmp_path / "results/electronics/scale"
    assert (
        (dest / "ann.json").exists()
        and (dest / "ranks_x.parquet").exists()
        and not (dest / "tail-scale-ann.log").exists()
    )
    record = json.loads((dest / "remote_run.json").read_text())["steps"][0]
    assert record["hours"] == 2.0 and record["gpu"] == "none (CPU)" and record["versions"]["faiss-cpu"] == "1.16.1"
