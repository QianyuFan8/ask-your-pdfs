"""Exact (brute-force) cosine similarity search with numpy.

Vectors are L2-normalized once, so cosine similarity is a single matrix-vector product.
At take-home scale (thousands of chunks) exact search is fast and has perfect recall;
see README "Scalability" for when an ANN index would be needed.
"""

from __future__ import annotations

import numpy as np


def l2_normalize(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.maximum(norms, 1e-12)


class DenseIndex:
    def __init__(self, dim: int | None = None):
        self.matrix = np.zeros((0, dim or 0), dtype=np.float32)

    def __len__(self) -> int:
        return self.matrix.shape[0]

    def add(self, vectors: np.ndarray) -> None:
        vectors = l2_normalize(np.atleast_2d(vectors))
        if len(self) == 0:
            self.matrix = vectors
        else:
            self.matrix = np.vstack([self.matrix, vectors])

    def similarities(self, query_vec: np.ndarray) -> np.ndarray:
        if len(self) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.matrix @ l2_normalize(query_vec).ravel()

    def search(self, query_vec: np.ndarray, top_n: int) -> list[tuple[int, float]]:
        sims = self.similarities(query_vec)
        if sims.size == 0:
            return []
        n = min(top_n, sims.size)
        idx = np.argpartition(-sims, n - 1)[:n]
        idx = idx[np.argsort(-sims[idx], kind="stable")]
        return [(int(i), float(sims[i])) for i in idx]
