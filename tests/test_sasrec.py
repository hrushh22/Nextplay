import json
from pathlib import Path

import numpy as np
import pytest
from test_eval import make_data

torch = pytest.importorskip("torch")

from nextplay.models import sasrec  # noqa: E402
from nextplay.sequential import run  # noqa: E402

SMALL = sasrec.Config(dim=16, layers=1, length=8, batch=32, max_epochs=3, patience=10)


def test_sequences_hold_only_training_events() -> None:
    data = make_data()
    cutoff = data.bounds[1][0]
    index, item_of = sasrec.vocabulary(data, cutoff)
    rows = sasrec.sequences(data, cutoff, 4, None, index)
    assert rows and all(2 <= len(r) <= 5 for r in rows)
    assert all((r > sasrec.UNK).all() for r in rows)  # everything before the cutoff is in the vocabulary
    unseen = np.setdiff1d(np.arange(data.n_items), data.item[data.ts < cutoff])
    assert (index[unseen] == sasrec.UNK).all()


def test_the_model_is_causal() -> None:
    model = sasrec.SASRec(SMALL, 20).eval()
    a = torch.tensor([[2, 3, 4, 5]])
    b = torch.tensor([[2, 3, 9, 9]])
    assert torch.allclose(model(a)[:, :2], model(b)[:, :2], atol=1e-6)
    padded = torch.tensor([[2, 3, sasrec.PAD, sasrec.PAD]])
    assert torch.allclose(model(padded)[:, :2], model(a)[:, :2], atol=1e-6)


def test_end_to_end(tmp_path: Path) -> None:
    data = make_data()
    run(data, tmp_path, [SMALL], {}, monitor_events=50, resamples=100, meta={"code_commit": "test"})
    summary = json.loads((tmp_path / "summary_sasrec.json").read_text())
    log = summary["tuning"][0]["epochs"]
    assert log[-1]["loss"] < log[0]["loss"] and (tmp_path / "ranks_sasrec_s2.parquet").exists()
