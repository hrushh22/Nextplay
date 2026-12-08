"""Log every result summary to a local MLflow store (mlflow.db), one run per system including each tuning trial.

uv run --group tracking python scripts/log_mlflow.py && uv run --group tracking mlflow ui
"""

from __future__ import annotations

import json
from pathlib import Path

import mlflow

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
    for path in sorted((ROOT / "results").glob("*/*/summary_*.json")):
        s = json.loads(path.read_text(encoding="utf-8"))
        category, window = path.parts[-3], path.parts[-2]
        mlflow.set_experiment(f"{category}-{window}")
        with mlflow.start_run(run_name=s["system"]):
            mlflow.log_params({k: str(v) for k, v in s["config"].items()} | {"code_commit": s["code_commit"]})
            for part, entry in s["slices"].items():
                for metric, m in entry["metrics"].items():
                    mlflow.log_metric(f"{part}.{metric.replace('@', '_at_')}", m["mean"])
            mlflow.log_metric("coverage_at_10", s["coverage@10"])
            for i, trial in enumerate(s["tuning"]):
                with mlflow.start_run(run_name=f"{s['system']}-trial-{i}", nested=True):
                    mlflow.log_params({k: str(v) for k, v in trial["config"].items()})
                    mlflow.log_metric("tuning.ndcg_at_10", trial["ndcg@10"])
        print(f"logged {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
