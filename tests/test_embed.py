import numpy as np

from nextplay.embed import encode_all


def test_encode_all_restores_the_original_order() -> None:
    texts = ["ccc", "a", "bb", "dddd", ""]
    seen: list[list[str]] = []

    def encode(batch: list[str]) -> np.ndarray:
        seen.append(batch)
        return np.array([[len(t), t.count("a")] for t in batch], np.float32)

    out = encode_all(texts, encode, batch=2)
    assert out[:, 0].tolist() == [3, 1, 2, 4, 0]
    assert out[:, 1].tolist() == [0, 1, 0, 0, 0]
    assert seen[0] == ["", "a"]  # similar lengths are batched together
