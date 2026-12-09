"""Rebuild the local MLflow store (mlflow.db) from results/: one run per system summary, tuning trials nested.

The store is derived and git-ignored, so each call deletes it and logs everything again; reruns never duplicate.

uv run --group tracking python scripts/log_mlflow.py && uv run --group tracking mlflow ui
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow

ROOT = Path(__file__).resolve().parents[1]


def flat(config: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Nested configs (the ranker's holds its retriever's) become dotted parameter names."""
    out: dict[str, str] = {}
    for key, value in config.items():
        if isinstance(value, dict):
            out |= flat(value, f"{prefix}{key}.")
        else:
            out[f"{prefix}{key}"] = str(value)
    return out


def main() -> None:
    (ROOT / "mlflow.db").unlink(missing_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    for path in sorted((ROOT / "results").glob("*/*/summary_*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        category, window = path.parts[-3], path.parts[-2]
        mlflow.set_experiment(f"{category}-{window}")
        with mlflow.start_run(run_name=s["system"]):
            mlflow.log_params(flat(s["config"]) | {"code_commit": s["code_commit"]})
            for part, entry in s["slices"].items():
                for metric, m in entry["metrics"].items():
                    mlflow.log_metric(f"{part}.{metric.replace('@', '_at_')}", m["mean"])
            mlflow.log_metric("coverage_at_10", s["coverage@10"])
            for i, trial in enumerate(s.get("tuning", [])):
                with mlflow.start_run(run_name=f"{s['system']}-trial-{i}", nested=True):
                    mlflow.log_params(flat(trial["config"]))
                    for key, value in trial.items():  # each runner tunes on its own metric
                        if isinstance(value, int | float):
                            mlflow.log_metric(f"tuning.{key.replace('@', '_at_')}", value)
        print(f"logged {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
