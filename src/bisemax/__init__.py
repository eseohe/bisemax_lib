"""BiSemAx — Bipolar Semantic Axes.

Extract *signed layers* of meaning from a corpus. Each layer is a bipolar
semantic axis (the leading principal direction of a deflated sentence-embedding
matrix); words project onto it with a signed score, so every layer is reported
as two opposing poles — positive and negative — plus exemplar sentences.
"""

from .axes import BiSemAx, SignedLayer, extract_signed_layers
from .embedding import SentenceEmbedder
from .peeling import decay_constant, deflate, participation_ratio, top_axis
from .seeded import seed_axis, seeded_top_axis
from .utils import (
    aggressive_clean,
    build_vocabulary,
    clean_word_list,
    document_frequencies,
    l2_normalize,
    split_sentences,
    tokenize,
)

__all__ = [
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
    "document_frequencies",
    "aggressive_clean",
    "clean_word_list",
    "tokenize",
    "l2_normalize",
]

__version__ = "0.1.0"
