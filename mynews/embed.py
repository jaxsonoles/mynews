"""Local CPU embeddings. Loaded lazily so the API and the tests never pay for it."""
from pathlib import Path
from typing import Protocol

import numpy as np

from . import tuning


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length float32 row per text."""
        ...


class FastEmbedder:
    def __init__(self, cache_dir: Path, model: str = tuning.EMBED_MODEL) -> None:
        self._cache_dir = cache_dir
        self._name = model
        self._model = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, tuning.EMBED_DIM), dtype=np.float32)
        if self._model is None:
            from fastembed import TextEmbedding  # slow import; keep it off the API path

            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(self._name, cache_dir=str(self._cache_dir))
        out = np.asarray(list(self._model.embed(texts, batch_size=32)), dtype=np.float32)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms
