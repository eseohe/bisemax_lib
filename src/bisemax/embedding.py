"""Sentence / word embedding for BiSemAx.

A thin, lazily-loaded wrapper around ``sentence-transformers`` that always
returns L2-normalised vectors — the geometry the eigen-peeling expects.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from .utils import l2_normalize


class SentenceEmbedder:
    """Embeds texts into unit-norm dense vectors using sentence-transformers.

    The underlying model is loaded lazily on first ``encode`` so that importing
    BiSemAx (and constructing the estimator) stays cheap.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        """Initialize the embedder.

        Args:
            model_name: Name of the sentence-transformer model to load.
            device: ``'cuda'``, ``'cpu'`` or ``None`` to auto-detect.
            normalize: L2-normalise every returned embedding (default ``True``).
        """
        self.model_name = model_name
        self.normalize = normalize
        self._device = device
        self._model = None

    @property
    def model(self):
        """The underlying ``SentenceTransformer`` (loaded on first access)."""
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer

            device = self._device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self._device = device
            self._model = SentenceTransformer(self.model_name, device=device)
        return self._model

    @property
    def device(self) -> Optional[str]:
        """Resolved device string (``None`` until the model is loaded)."""
        return self._device

    def encode(
        self,
        texts: List[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode ``texts`` into an ``(N, D)`` float64 array of unit vectors."""
        if len(texts) == 0:
            return np.empty((0, 0), dtype=np.float64)

        emb = self.model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        ).astype(np.float64)

        if self.normalize:
            emb = l2_normalize(emb)
        return emb
