"""The :class:`BiSemAx` estimator — extract signed layers from a corpus."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .embedding import SentenceEmbedder
from .peeling import decay_constant, deflate, participation_ratio, top_axis
from .seeded import seed_axis, seeded_top_axis
from .utils import (
    build_vocabulary,
    clean_word_list,
    document_frequencies,
    split_sentences,
)

# A seed is a (positive_words, negative_words) pair. Either a single seed
# applied to every layer, or a {layer_index: seed} mapping.
Seed = Tuple[Sequence[str], Sequence[str]]
SeedSpec = Optional[Union[Seed, Dict[int, Seed]]]
LamSpec = Union[float, Dict[int, float]]


@dataclass
class SignedLayer:
    """One bipolar semantic axis peeled from the corpus.

    Attributes:
        index: 0-based layer position.
        var_explained: Fraction of variance the axis explains.
        positive: ``[(word, score), ...]`` for the positive pole (score > 0).
        negative: ``[(word, score), ...]`` for the negative pole (score < 0).
        positive_sentences: Exemplar sentences loading most on the + pole.
        negative_sentences: Exemplar sentences loading most on the − pole.
        axis: The unit axis vector ``v`` (shape ``(d,)``).
        seeded: Whether this layer was tilted toward a seed.
        lam: Seed-tilt strength used for this layer (0.0 if unseeded).
    """

    index: int
    var_explained: float
    positive: List[Tuple[str, float]]
    negative: List[Tuple[str, float]]
    positive_sentences: List[str] = field(default_factory=list)
    negative_sentences: List[str] = field(default_factory=list)
    axis: Optional[np.ndarray] = None
    seeded: bool = False
    lam: float = 0.0

    @property
    def label(self) -> str:
        return f"Layer {self.index + 1}"

    @property
    def keywords(self) -> List[Tuple[str, float]]:
        """Both poles ranked by absolute score (descending)."""
        merged = self.positive + self.negative
        return sorted(merged, key=lambda kv: abs(kv[1]), reverse=True)

    def to_dict(self, include_axis: bool = False) -> dict:
        """JSON-serialisable view of the layer."""
        d = {
            "label": self.label,
            "var_explained": self.var_explained,
            "seeded": self.seeded,
            "lam": self.lam,
            "positive_keywords": [[w, s] for w, s in self.positive],
            "negative_keywords": [[w, s] for w, s in self.negative],
            "positive_sentences": list(self.positive_sentences),
            "negative_sentences": list(self.negative_sentences),
        }
        if include_axis and self.axis is not None:
            d["axis"] = self.axis.tolist()
        return d

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        pos = ", ".join(w for w, _ in self.positive[:4])
        neg = ", ".join(w for w, _ in self.negative[:4])
        return (
            f"SignedLayer({self.label}, var={self.var_explained:.4f}, "
            f"+[{pos}] / -[{neg}])"
        )


def _pick_pole(
    order: np.ndarray,
    used: set,
    word_list: List[str],
    W: np.ndarray,
    proj_w: np.ndarray,
    top_n: int,
    diversity_threshold: float,
) -> List[Tuple[str, float]]:
    """Greedy MMR selection of words along one pole, skipping near-duplicates."""
    kws: List[Tuple[str, float]] = []
    embs: List[np.ndarray] = []
    for idx in order:
        if len(kws) >= top_n:
            break
        w = word_list[idx]
        if w in used:
            continue
        e = W[idx]
        if any(np.dot(e, p) > diversity_threshold for p in embs):
            continue
        kws.append((w, float(proj_w[idx])))
        embs.append(e)
        used.add(w)
    return kws


def extract_signed_layers(
    sentence_embeddings: np.ndarray,
    word_list: List[str],
    word_embeddings: np.ndarray,
    sentences: Optional[List[str]] = None,
    n_layers: int = 6,
    centering: str = "uncentered",
    top_n_keywords: int = 10,
    top_n_sentences: int = 5,
    diversity_threshold: float = 0.6,
    seeds: SeedSpec = None,
    lam: LamSpec = 1.0,
    embedder=None,
) -> List[SignedLayer]:
    """Peel ``n_layers`` bipolar semantic axes from an embedding matrix.

    This is the functional core. :class:`BiSemAx` wraps it with embedding,
    tokenisation, and bookkeeping. Each layer scores every candidate word's
    *signed* projection onto the current axis and reports both poles separately;
    a word, once chosen on a pole, is not reused on that pole in later layers.

    Args:
        sentence_embeddings: ``(n_sent, d)`` L2-normalised basis matrix.
        word_list: Candidate vocabulary.
        word_embeddings: ``(n_word, d)`` L2-normalised word vectors (scored, not
            deflated).
        sentences: Raw sentences for exemplar reporting (optional).
        n_layers: Number of axes to peel.
        centering: ``"uncentered"`` or ``"centered"`` (see :mod:`bisemax.peeling`).
        seeds: ``None`` (unsupervised), a single ``(pos, neg)`` seed for every
            layer, or a ``{layer_index: (pos, neg)}`` mapping for specific layers.
        lam: Seed-tilt strength — a float, or ``{layer_index: float}``.
        embedder: Used to encode out-of-vocabulary seed words when needed.

    Returns:
        A list of :class:`SignedLayer`.
    """
    S = np.asarray(sentence_embeddings, dtype=np.float64).copy()
    W = np.asarray(word_embeddings, dtype=np.float64)

    def layer_seed(i: int) -> Optional[Seed]:
        if seeds is None:
            return None
        if isinstance(seeds, dict):
            return seeds.get(i)
        return seeds

    def layer_lam(i: int) -> float:
        return float(lam.get(i, 0.0)) if isinstance(lam, dict) else float(lam)

    used_pos: set = set()
    used_neg: set = set()
    layers: List[SignedLayer] = []

    for i in range(n_layers):
        sd = layer_seed(i)
        if sd is None:
            v, var = top_axis(S, centering=centering)
            this_lam = 0.0
        else:
            v0 = seed_axis(sd[0], sd[1], embedder=embedder, W=W, word_list=word_list)
            this_lam = layer_lam(i)
            v, var = seeded_top_axis(S, v0, this_lam)

        proj_w = W @ v
        pos = _pick_pole(
            np.argsort(-proj_w), used_pos, word_list, W, proj_w,
            top_n_keywords, diversity_threshold,
        )
        neg = _pick_pole(
            np.argsort(proj_w), used_neg, word_list, W, proj_w,
            top_n_keywords, diversity_threshold,
        )

        pos_sents: List[str] = []
        neg_sents: List[str] = []
        if sentences is not None:
            proj_s = S @ v  # S already deflated of prior layers
            pos_sents = [sentences[j] for j in np.argsort(-proj_s)[:top_n_sentences]]
            neg_sents = [sentences[j] for j in np.argsort(proj_s)[:top_n_sentences]]

        layers.append(
            SignedLayer(
                index=i,
                var_explained=var,
                positive=pos,
                negative=neg,
                positive_sentences=pos_sents,
                negative_sentences=neg_sents,
                axis=v,
                seeded=sd is not None,
                lam=this_lam,
            )
        )

        S = deflate(S, v)

    return layers


class BiSemAx:
    """Bipolar Semantic Axes — extract signed layers of meaning from a corpus.

    The estimator embeds a corpus at the sentence level, builds a candidate
    vocabulary, then iteratively peels the leading principal axis of the
    sentence matrix. Each axis is a *bipolar semantic axis*: words project onto
    it with a signed score, so every layer is reported as two opposing poles
    plus the exemplar sentences that anchor them.

    Examples
    --------
    >>> from bisemax import BiSemAx
    >>> model = BiSemAx(n_layers=5)
    >>> model.fit(corpus)                       # corpus: list[str]
    >>> for layer in model.layers_:
    ...     print(layer.label, layer.var_explained)
    ...     print("  +", [w for w, _ in layer.positive])
    ...     print("  -", [w for w, _ in layer.negative])

    Seed a specific concept onto a layer::

    >>> model.fit(corpus, seeds=(["joy", "hope"], ["grief", "despair"]), lam=1.0)
    """

    def __init__(
        self,
        n_layers: int = 6,
        model_name: str = "all-MiniLM-L6-v2",
        centering: str = "uncentered",
        top_n_keywords: int = 10,
        top_n_sentences: int = 5,
        diversity_threshold: float = 0.6,
        unit: str = "sentence",
        min_sentence_chars: int = 15,
        max_sentences: Optional[int] = None,
        clean_vocabulary: bool = True,
        prune_vocabulary: bool = False,
        min_freq: int = 2,
        min_df: int = 3,
        max_word_len: int = 15,
        ascii_only: bool = True,
        embedder: Optional[SentenceEmbedder] = None,
        device: Optional[str] = None,
    ):
        """Configure the estimator.

        Args:
            n_layers: Number of bipolar axes to peel.
            model_name: sentence-transformers model for embeddings.
            centering: ``"uncentered"`` (default) or ``"centered"``.
            top_n_keywords: Words to report per pole, per layer.
            top_n_sentences: Exemplar sentences to report per pole, per layer.
            diversity_threshold: Cosine above which a candidate is treated as a
                near-duplicate of an already-chosen keyword (MMR).
            unit: ``"sentence"`` builds the basis from corpus sentences;
                ``"document"`` embeds each document as a single row.
            min_sentence_chars: Drop sentences shorter than this (sentence unit).
            max_sentences: Cap on the number of basis rows (``None`` = no cap).
            clean_vocabulary: Apply aggressive token cleaning to the vocabulary
                (drop filler/markup tokens; see :func:`bisemax.aggressive_clean`).
            prune_vocabulary: Additionally prune the vocabulary with
                :func:`bisemax.clean_word_list` (frequency / document-frequency /
                length / ascii / concatenation filters) — the cleaning used in
                the experiments. Off by default so small corpora are unaffected.
            min_freq: Minimum total occurrences (used when ``prune_vocabulary``).
            min_df: Minimum number of documents a token must appear in (used when
                ``prune_vocabulary``).
            max_word_len: Maximum token length (used when ``prune_vocabulary``).
            ascii_only: Drop non-ASCII tokens (used when ``prune_vocabulary``).
            embedder: Pre-built :class:`SentenceEmbedder` (overrides
                ``model_name``/``device``).
            device: ``'cuda'``/``'cpu'``/``None`` (auto) for the default embedder.
        """
        if unit not in ("sentence", "document"):
            raise ValueError(f"unit must be 'sentence' or 'document', got {unit!r}")
        self.n_layers = n_layers
        self.model_name = model_name
        self.centering = centering
        self.top_n_keywords = top_n_keywords
        self.top_n_sentences = top_n_sentences
        self.diversity_threshold = diversity_threshold
        self.unit = unit
        self.min_sentence_chars = min_sentence_chars
        self.max_sentences = max_sentences
        self.clean_vocabulary = clean_vocabulary
        self.prune_vocabulary = prune_vocabulary
        self.min_freq = min_freq
        self.min_df = min_df
        self.max_word_len = max_word_len
        self.ascii_only = ascii_only
        self.embedder = embedder or SentenceEmbedder(model_name, device=device)

        # Populated by fit().
        self.layers_: List[SignedLayer] = []
        self.sentences_: List[str] = []
        self.vocabulary_: List[str] = []
        self.word_counts_: Dict[str, int] = {}
        self.spectrum_: List[float] = []
        self.participation_ratio_: Optional[float] = None
        self.decay_constant_: Optional[float] = None

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        corpus: Union[str, Sequence[str]],
        seeds: SeedSpec = None,
        lam: LamSpec = 1.0,
        cached_sentence_embeddings: Optional[np.ndarray] = None,
    ) -> "BiSemAx":
        """Extract signed layers from ``corpus``.

        Args:
            corpus: A single document string or a list of document strings.
            seeds: Optional seeding (see :func:`extract_signed_layers`).
            lam: Seed-tilt strength (see :func:`extract_signed_layers`).
            cached_sentence_embeddings: Pre-computed basis embeddings to reuse
                instead of re-encoding (must align with the built basis units).

        Returns:
            ``self``.
        """
        if isinstance(corpus, str):
            corpus = [corpus]
        corpus = [d for d in corpus if d and d.strip()]
        if not corpus:
            raise ValueError("corpus is empty")

        units = self._build_units(corpus)
        if not units:
            raise ValueError(
                "no basis units produced; check min_sentence_chars / input text"
            )
        self.sentences_ = units

        full_text = "\n".join(corpus)
        self.vocabulary_, self.word_counts_ = build_vocabulary(
            full_text, clean=self.clean_vocabulary
        )
        if self.prune_vocabulary:
            doc_freq = document_frequencies(corpus, clean=self.clean_vocabulary)
            self.vocabulary_ = clean_word_list(
                self.vocabulary_,
                self.word_counts_,
                min_freq=self.min_freq,
                max_len=self.max_word_len,
                ascii_only=self.ascii_only,
                doc_freq=doc_freq,
                min_df=self.min_df,
            )
        if not self.vocabulary_:
            raise ValueError("empty vocabulary after cleaning")

        if cached_sentence_embeddings is not None:
            from .utils import l2_normalize

            S = l2_normalize(np.asarray(cached_sentence_embeddings, dtype=np.float64))
            self.sentences_ = units[: len(S)]
        else:
            S = self.embedder.encode(self.sentences_)

        W = self.embedder.encode(self.vocabulary_)

        self.layers_ = extract_signed_layers(
            S,
            self.vocabulary_,
            W,
            sentences=self.sentences_,
            n_layers=self.n_layers,
            centering=self.centering,
            top_n_keywords=self.top_n_keywords,
            top_n_sentences=self.top_n_sentences,
            diversity_threshold=self.diversity_threshold,
            seeds=seeds,
            lam=lam,
            embedder=self.embedder,
        )

        self.spectrum_ = [L.var_explained for L in self.layers_]
        self.participation_ratio_ = participation_ratio(self.spectrum_)
        self.decay_constant_ = decay_constant(self.spectrum_)
        return self

    def fit_transform(self, corpus, **kwargs) -> List[SignedLayer]:
        """Fit and return ``layers_``."""
        self.fit(corpus, **kwargs)
        return self.layers_

    # -------------------------------------------------------------- helpers
    def _build_units(self, corpus: Sequence[str]) -> List[str]:
        if self.unit == "document":
            units = [d.strip() for d in corpus if d.strip()]
        else:
            units = []
            for doc in corpus:
                units.extend(split_sentences(doc, min_chars=self.min_sentence_chars))
        if self.max_sentences is not None:
            units = units[: self.max_sentences]
        return units

    def get_layer(self, index: int) -> SignedLayer:
        """Return the :class:`SignedLayer` at ``index``."""
        return self.layers_[index]

    def to_dict(self, name: Optional[str] = None, include_axis: bool = False) -> dict:
        """JSON-serialisable summary of the fitted model."""
        payload = {
            "n_layers": self.n_layers,
            "centering": self.centering,
            "n_units": len(self.sentences_),
            "vocab_size": len(self.vocabulary_),
            "participation_ratio": self.participation_ratio_,
            "decay_constant": self.decay_constant_,
            "spectrum": list(self.spectrum_),
            "layers": [L.to_dict(include_axis=include_axis) for L in self.layers_],
        }
        return {name: payload} if name else payload

    def to_json(self, path: str, name: Optional[str] = None, indent: int = 2) -> str:
        """Write :meth:`to_dict` to ``path`` and return the path."""
        import json

        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(name=name), fh, indent=indent)
        return path

    def summary(self) -> str:
        """Human-readable summary of the peeled layers."""
        lines = [
            f"BiSemAx ({self.centering}) — {len(self.layers_)} signed layers "
            f"over {len(self.sentences_)} units, vocab {len(self.vocabulary_)}",
        ]
        if self.participation_ratio_ is not None:
            lines.append(
                f"  participation_ratio={self.participation_ratio_:.3f}  "
                f"decay_constant={self.decay_constant_:.4f}"
            )
        for L in self.layers_:
            pos = ", ".join(w for w, _ in L.positive[:6])
            neg = ", ".join(w for w, _ in L.negative[:6])
            tag = f" (seeded λ={L.lam:g})" if L.seeded else ""
            lines.append(f"{L.label}  var={L.var_explained:.4f}{tag}")
            lines.append(f"    + {pos}")
            lines.append(f"    - {neg}")
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        state = f"{len(self.layers_)} layers" if self.layers_ else "unfitted"
        return f"BiSemAx(n_layers={self.n_layers}, centering={self.centering!r}, {state})"
