"""Smoke tests: the package imports and exposes its public API."""

import bisemax


def test_version():
    assert isinstance(bisemax.__version__, str)


def test_public_api():
    for name in [
        "BiSemAx",
        "SignedLayer",
        "extract_signed_layers",
        "SentenceEmbedder",
        "top_axis",
        "deflate",
        "participation_ratio",
        "decay_constant",
        "seed_axis",
        "seeded_top_axis",
        "split_sentences",
        "build_vocabulary",
        "l2_normalize",
    ]:
        assert hasattr(bisemax, name), f"missing public symbol: {name}"


def test_estimator_constructs():
    model = bisemax.BiSemAx(n_layers=3)
    assert model.n_layers == 3
    assert model.layers_ == []
