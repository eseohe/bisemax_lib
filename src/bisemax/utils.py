"""Shared numerical and text helpers for BiSemAx."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

# Sentence splitter: break on ., ! or ? followed by whitespace.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Functional filler / markup artifacts that pollute an unsupervised vocabulary.
_ARTIFACTS = {"gt", "x200b", "amp", "nbsp", "http", "https", "www"}
_NARRATIVE_NOISE = {
    "really", "think", "know", "see", "much", "seems", "seem", "still",
    "good", "well", "always", "like", "even", "though", "maybe", "actually",
    "thing", "things", "going", "went", "gone", "back", "come", "came",
    "just", "more", "want", "wanted", "got", "get", "would", "could",
    "something", "anything", "nothing", "everything", "someone", "anyone",
    "everyone", "somebody", "anybody", "everybody", "don", "dont", "didnt",
    "doesnt", "cant", "couldnt", "wont", "wouldnt", "ive", "im", "youre",
    "hes", "shes", "theyre", "one", "two", "also", "since", "ever", "never",
    "every", "each", "many", "lot", "way", "make", "made", "take", "took",
}


def l2_normalize(X: np.ndarray, axis: int = 1, eps: float = 1e-9) -> np.ndarray:
    """Return ``X`` with each row (along ``axis``) scaled to unit L2 norm.

    Zero-length rows are left unchanged (their norm is clamped to 1.0) so the
    operation never divides by zero.
    """
    X = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(X, axis=axis, keepdims=True)
    n[n < eps] = 1.0
    return X / n


def split_sentences(text: str, min_chars: int = 15) -> List[str]:
    """Split raw text into sentences, dropping fragments shorter than ``min_chars``."""
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) >= min_chars]


def aggressive_clean(tokens: List[str], min_length: int = 3) -> List[str]:
    """Drop markup artifacts, narrative filler, non-alphabetic, and short tokens."""
    cleaned = []
    for t in tokens:
        t = t.lower()
        if t in _ARTIFACTS or t in _NARRATIVE_NOISE:
            continue
        if len(t) < min_length:
            continue
        if not t.isalpha():
            continue
        cleaned.append(t)
    return cleaned


def tokenize(text: str) -> List[str]:
    """Lowercase alphabetic tokenizer (fallback when no external tokenizer)."""
    return re.findall(r"[a-zA-Z]+", text.lower())


def build_vocabulary(
    text: str, clean: bool = True
) -> Tuple[List[str], Dict[str, int]]:
    """Tokenize ``text`` into a sorted unique vocabulary and a frequency table.

    Args:
        text: Raw corpus text (already concatenated across documents).
        clean: Apply :func:`aggressive_clean` to drop filler/markup tokens.

    Returns:
        ``(words, counts)`` where ``words`` is the sorted unique vocabulary and
        ``counts`` maps each word to its corpus frequency.
    """
    toks = tokenize(text)
    if clean:
        toks = aggressive_clean(toks)
    counts = Counter(toks)
    return sorted(counts.keys()), dict(counts)
