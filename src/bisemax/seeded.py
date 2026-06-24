"""Seeded bipolar axes — tilt a discovered axis toward a concept.

Unsupervised peeling takes the top principal direction of the sentence matrix
(pure variance). SemAxis / POLAR take a *seed* direction
``v0 = mean(pos seeds) - mean(neg seeds)`` (pure concept, no variance). Seeded
peeling maximises a blend::

    maximise  vᵀ Σ v  +  λ · scale · (vᵀ v0)²      s.t. ‖v‖ = 1

whose solution is the top eigenvector of the *tilted* covariance::

    M(λ) = Σ + λ · scale · v0 v0ᵀ ,

with ``Σ`` the centered covariance of ``S`` and ``scale`` its top eigenvalue so
that ``λ`` is dimensionless and comparable across corpora.

* ``λ = 0``     → exactly the unsupervised axis (pure variance).
* ``λ → ∞``     → ``v0`` itself (pure seed direction, i.e. SemAxis / POLAR).
* ``0 < λ < ∞`` → highest-variance direction tilted toward the seed.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .utils import l2_normalize


def seed_axis(
    pos_words: Sequence[str],
    neg_words: Sequence[str],
    embedder=None,
    W: Optional[np.ndarray] = None,
    word_list: Optional[List[str]] = None,
) -> np.ndarray:
    """``v0 = normalise(mean(pos embeddings) - mean(neg embeddings))``.

    Seed embeddings are looked up in ``(W, word_list)`` when available, otherwise
    encoded directly with ``embedder`` (so seeds need not be in the vocabulary).
    """

    def emb(words: Sequence[str]) -> np.ndarray:
        vecs = []
        for w in words:
            if word_list is not None and W is not None and w in word_list:
                vecs.append(W[word_list.index(w)])
            elif embedder is not None:
                vecs.append(embedder.encode([w])[0])
            else:
                raise ValueError("provide either (W, word_list) or an embedder")
        return l2_normalize(np.asarray(vecs, dtype=np.float64))

    v0 = emb(pos_words).mean(0) - emb(neg_words).mean(0)
    n = np.linalg.norm(v0)
    return v0 / (n if n > 1e-9 else 1.0)


def seeded_top_axis(
    S: np.ndarray, v0: np.ndarray, lam: float
) -> Tuple[np.ndarray, float]:
    """Top eigenvector of ``Σ + λ·scale·v0 v0ᵀ`` and its variance fraction.

    With ``lam == 0`` this returns the ordinary top principal component of ``S``
    (matching the unsupervised, centered axis up to sign).
    """
    Sc = S - S.mean(0, keepdims=True)
    Sigma = (Sc.T @ Sc) / max(len(Sc) - 1, 1)
    eigvals = np.linalg.eigvalsh(Sigma)
    scale = float(eigvals[-1])
    M = Sigma + lam * scale * np.outer(v0, v0)
    _, V = np.linalg.eigh(M)
    v = V[:, -1]
    if v @ v0 < 0:  # orient: + pole = positive seeds
        v = -v
    var_explained = float((v @ Sigma @ v) / (np.trace(Sigma) + 1e-12))
    return v, var_explained
