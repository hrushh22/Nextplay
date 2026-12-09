"""ONNX versions of the user tower and the DCN-v2 ranker, and the onnxruntime sessions that run them.

The user tower graph takes the history already looked up (ID indices, frozen text rows and positions, built with
numpy), so the exported file does not carry the item text table, which is hundreds of MB at 1.6M items.
It handles one user per call, which is what the service does. The torch models stay the reference:
tests compare the two within 1e-5.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import Tensor, nn

from nextplay.models import dcn, twotower

Floats = NDArray[np.float32]
Ints = NDArray[np.int64]

TOWER_FILE = "tower.onnx"
RANKER_FILE = "ranker.onnx"


class UserTowerGraph(nn.Module):  # type: ignore[misc,unused-ignore]
    """`TwoTower.user_vectors` for a single user, written without scatter ops: a plain softmax over the history."""

    def __init__(self, tower: twotower.TwoTower) -> None:
        super().__init__()
        self.tower = tower

    def forward(self, ids: Tensor, text: Tensor, position: Tensor) -> Tensor:
        t = self.tower
        x = torch.cat([t.id_embedding(ids), t.text_projection(text)], dim=1)
        h = x + t.position(position)
        w = torch.softmax(t.attention(h).squeeze(1), dim=0)
        pooled = (h * w.unsqueeze(1)).sum(dim=0, keepdim=True)
        return F.normalize(t.user_mlp(torch.cat([pooled, h[-1:]], dim=1)), dim=1)


def export(tower: twotower.TwoTower, ranker: dcn.DCNv2, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    tower.eval()
    ranker.eval()
    length = tower.cfg.history
    text_dim = tower.text_projection.in_features
    ids = torch.zeros(min(3, length), dtype=torch.int64)
    text = torch.zeros(len(ids), text_dim)
    with torch.no_grad():
        torch.onnx.export(
            UserTowerGraph(tower).eval(),
            (ids, text, torch.arange(len(ids) - 1, -1, -1)),
            str(directory / TOWER_FILE),
            input_names=["ids", "text", "position"],
            output_names=["query"],
            dynamic_axes={"ids": {0: "history"}, "text": {0: "history"}, "position": {0: "history"}},
            opset_version=17,
            dynamo=False,
        )
        width = len(ranker.mean)
        torch.onnx.export(
            ranker,
            (torch.zeros(4, width),),
            str(directory / RANKER_FILE),
            input_names=["features"],
            output_names=["logits"],
            dynamic_axes={"features": {0: "candidates"}},
            opset_version=17,
            dynamo=False,
        )


class OnnxModels:
    """The two sessions. `ids` and `text` are the tower's lookup tables (item -> ID index, item -> frozen text row)."""

    def __init__(self, directory: Path, ids: Ints, text: Floats, history: int, threads: int = 1) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        self.tower = ort.InferenceSession(str(directory / TOWER_FILE), options, providers=providers)
        self.ranker = ort.InferenceSession(str(directory / RANKER_FILE), options, providers=providers)
        self.ids, self.text, self.history = ids, text, history

    def query(self, history: Ints) -> Floats:
        """(1, dim) unit query vector for one user's history, oldest first."""
        tail = np.asarray(history[-self.history :], dtype=np.int64)
        out: Floats = self.tower.run(
            None, {"ids": self.ids[tail], "text": self.text[tail], "position": np.arange(len(tail) - 1, -1, -1)}
        )[0]
        return out

    def logits(self, block: Floats) -> Floats:
        """Ranker logits for a (candidates, features) block."""
        out: Floats = self.ranker.run(None, {"features": np.ascontiguousarray(block, dtype=np.float32)})[0]
        return out
