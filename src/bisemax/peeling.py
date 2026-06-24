"""Core eigen-peeling primitives for Bipolar Semantic Axes.

A *bipolar semantic axis* is the leading principal direction of a (deflated)
sentence-embedding matrix. Words project onto that axis with a *signed* score:
the positive pole and the negative pole are two opposing senses the corpus puts
in tension. Repeatedly extracting the top axis and *peeling it away*
(deflation) yields a stack of orthogonal signed layers.

Two centering conventions are supported:

* ``"uncentered"`` — PCA on the raw L2-normalised matrix (the data are never
  globally de-meaned between layers). Layer 1 is the dominant shared semantic
  field. This is the convention used in the eigen-peeling papers.
* ``"centered"`` — the matrix is mean-centered before the PCA fit, so the axis
  is the principal direction of the *centered* data. The deflation step still
  operates on the original (uncentered) matrix, preserving the layer structure.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np


def top_axis(S: np.ndarray, centering: str = "uncentered") -> Tuple[np.ndarray, float]:
    """Top principal axis of ``S`` and its explained-variance ratio.

    Args:
        S: ``(n, d)`` matrix (the current, possibly deflated, embedding basis).
        centering: ``"uncentered"`` fits PCA on ``S`` as-is; ``"centered"`` fits
            on ``S - S.mean(0)``.

    Returns:
        ``(v, var_explained)`` — the unit axis ``v`` (shape ``(d,)``) and the
        fraction of variance it explains.
    """
    from sklearn.decomposition import PCA

    if centering == "centered":
        M = S - np.mean(S, axis=0)
    elif centering == "uncentered":
        M = S
    else:
        raise ValueError(
            f"centering must be 'uncentered' or 'centered', got {centering!r}"
        )

    pca = PCA(n_components=1).fit(M)
    v = pca.components_[0]
    var_explained = float(pca.explained_variance_ratio_[0])
    return v, var_explained


def deflate(S: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Peel axis ``v`` out of every row of ``S``: ``S - (S·v) vᵀ``."""
    proj = S @ v
    return S - np.outer(proj, v)


def participation_ratio(spectrum) -> float:
    """``PR = (Σλ)² / Σλ²`` — high when variance spreads evenly across layers."""
    lam = np.asarray(spectrum, dtype=np.float64)
    denom = float(np.sum(lam ** 2))
    if denom <= 0:
        return 0.0
    return float(np.sum(lam) ** 2 / denom)


def decay_constant(spectrum) -> float:
    """Slope of an exponential fit to ``λ(rank)``; smaller ⇒ flatter spectrum."""
    lam = np.asarray(spectrum, dtype=np.float64)
    lam = lam[lam > 0]
    if len(lam) < 2:
        return 0.0
    ranks = np.arange(len(lam))
    slope, _ = np.polyfit(ranks, np.log(lam), 1)
    return float(-slope)
