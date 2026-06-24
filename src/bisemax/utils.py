"""Shared numerical and text helpers for BiSemAx."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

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


def document_frequencies(
    documents: Sequence[str], clean: bool = True
) -> Dict[str, int]:
    """Count, per token, the number of documents it appears in (``min_df`` basis).

    Args:
        documents: List of raw document strings.
        clean: Apply :func:`aggressive_clean` before counting.

    Returns:
        ``{word: n_documents_containing_word}``.
    """
    df: Counter = Counter()
    for doc in documents:
        toks = tokenize(doc)
        if clean:
            toks = aggressive_clean(toks)
        df.update(set(toks))
    return dict(df)


def clean_word_list(
    word_list: Sequence[str],
    counts: Dict[str, int],
    min_freq: int = 2,
    max_len: int = 15,
    ascii_only: bool = True,
    doc_freq: Optional[Dict[str, int]] = None,
    min_df: int = 3,
) -> List[str]:
    """Prune a vocabulary of likely-noise tokens (mirrors the experiment setup).

    Drops tokens that are:

    * non-ASCII (when ``ascii_only``),
    * below ``min_freq`` total occurrences,
    * present in fewer than ``min_df`` documents (when ``doc_freq`` is given),
    * longer than ``max_len`` characters,
    * obvious concatenations — splittable into two sub-words that are *both*
      already in the (filtered) vocabulary.

    Args:
        word_list: Candidate vocabulary.
        counts: ``{word: total_frequency}`` (e.g. from :func:`build_vocabulary`).
        min_freq: Minimum total occurrences to keep a token.
        max_len: Maximum token length in characters.
        ascii_only: Drop tokens containing non-ASCII characters.
        doc_freq: Optional ``{word: n_documents}`` (from
            :func:`document_frequencies`); enables the ``min_df`` filter.
        min_df: Minimum number of documents a token must appear in.

    Returns:
        The filtered vocabulary, preserving input order.
    """
    valid = {
        w
        for w in word_list
        if counts.get(w, 0) >= min_freq
        and len(w) <= max_len
        and (not ascii_only or w.isascii())
        and (doc_freq is None or doc_freq.get(w, 0) >= min_df)
    }
    cleaned = []
    for word in word_list:
        if ascii_only and not word.isascii():
            continue
        if counts.get(word, 0) < min_freq:
            continue
        if doc_freq is not None and doc_freq.get(word, 0) < min_df:
            continue
        if len(word) > max_len:
            continue
        if any(word[:i] in valid and word[i:] in valid for i in range(5, len(word) - 3)):
            continue
        cleaned.append(word)
    return cleaned
