"""Pipeline tests for the numerical core (no model download required).

A deterministic stub embedder stands in for sentence-transformers so the peeling
math, signed poles, seeding, and the BiSemAx wrapper can be exercised offline.
"""

import numpy as np
import pytest

from bisemax import (
    BiSemAx,
    deflate,
    extract_signed_layers,
    l2_normalize,
    participation_ratio,
    seeded_top_axis,
    top_axis,
)


class StubEmbedder:
    """Hash-seeded random unit vectors — deterministic, no network."""

    def __init__(self, dim=16, normalize=True):
        self.dim = dim
        self.normalize = normalize

    def encode(self, texts, **kwargs):
        rows = []
        for t in texts:
            rng = np.random.default_rng(abs(hash(t)) % (2**32))
            rows.append(rng.standard_normal(self.dim))
        X = np.asarray(rows, dtype=np.float64)
        return l2_normalize(X) if self.normalize else X


def test_top_axis_and_deflate():
    rng = np.random.default_rng(0)
    S = l2_normalize(rng.standard_normal((40, 8)))
    v, var = top_axis(S, centering="uncentered")
    assert v.shape == (8,)
    assert np.isclose(np.linalg.norm(v), 1.0)
    assert 0.0 <= var <= 1.0

    Sd = deflate(S, v)
    # After peeling, the projection onto v is ~zero everywhere.
    assert np.allclose(Sd @ v, 0.0, atol=1e-9)


def test_centered_axis_runs():
    rng = np.random.default_rng(1)
    S = l2_normalize(rng.standard_normal((30, 6)))
    v, var = top_axis(S, centering="centered")
    assert v.shape == (6,)
    assert 0.0 <= var <= 1.0


def test_top_axis_rejects_bad_centering():
    S = np.eye(4)
    with pytest.raises(ValueError):
        top_axis(S, centering="nope")


def test_seeded_matches_unsupervised_at_lambda_zero():
    rng = np.random.default_rng(2)
    S = l2_normalize(rng.standard_normal((50, 10)))
    v_seed, _ = seeded_top_axis(S, np.zeros(S.shape[1]), 0.0)
    v_centered, _ = top_axis(S, centering="centered")
    # Equal up to sign.
    assert abs(abs(float(v_seed @ v_centered)) - 1.0) < 1e-6


def test_extract_signed_layers_shapes():
    rng = np.random.default_rng(3)
    S = l2_normalize(rng.standard_normal((60, 12)))
    words = [f"w{i}" for i in range(40)]
    W = l2_normalize(rng.standard_normal((40, 12)))
    sents = [f"sentence number {i} here" for i in range(60)]

    layers = extract_signed_layers(
        S, words, W, sentences=sents, n_layers=4, top_n_keywords=5, top_n_sentences=3,
    )
    assert len(layers) == 4
    for L in layers:
        assert len(L.positive) <= 5
        assert len(L.negative) <= 5
        # Positive pole has positive scores, negative pole negative scores.
        assert all(s >= 0 for _, s in L.positive)
        assert all(s <= 0 for _, s in L.negative)
        assert len(L.positive_sentences) <= 3
        assert L.axis is not None


def test_bisemax_fit_with_stub_embedder():
    corpus = [
        "The sea was calm and the sky was bright above the quiet harbour town.",
        "War broke out and the soldiers marched through the burning ruined city.",
        "She felt a deep and tender love that warmed her grieving heart.",
        "The machine computed the result and printed the data to the console.",
    ] * 5

    model = BiSemAx(n_layers=3, embedder=StubEmbedder(dim=24), top_n_keywords=6)
    model.fit(corpus)

    assert len(model.layers_) == 3
    assert model.vocabulary_, "vocabulary should be non-empty"
    assert len(model.spectrum_) == 3
    assert model.participation_ratio_ is not None
    assert model.decay_constant_ is not None
    # Each layer surfaces signed poles and exemplar sentences.
    assert model.layers_[0].positive
    assert model.layers_[0].positive_sentences

    d = model.to_dict(name="demo")
    assert "demo" in d
    assert len(d["demo"]["layers"]) == 3
    assert isinstance(model.summary(), str)


def test_bisemax_seeded_layer_flagged():
    corpus = [
        "Joy and hope filled the bright morning with laughter and song.",
        "Grief and despair sank the cold night into silence and sorrow.",
    ] * 8
    model = BiSemAx(n_layers=2, embedder=StubEmbedder(dim=24))
    model.fit(corpus, seeds={0: (["joy", "hope"], ["grief", "despair"])}, lam={0: 1.0})
    assert model.layers_[0].seeded is True
    assert model.layers_[0].lam == 1.0
    assert model.layers_[1].seeded is False


def test_participation_ratio_bounds():
    assert participation_ratio([1, 1, 1, 1]) == pytest.approx(4.0)
    assert participation_ratio([1, 0, 0, 0]) == pytest.approx(1.0)
    assert participation_ratio([0, 0, 0]) == 0.0
