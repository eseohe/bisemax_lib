# BiSemAx — Complete Usage Guide

This guide walks you through the **Bipolar Semantic Axes (BiSemAx)** library, from installation to producing and inspecting signed layers of meaning.

---

## Table of Contents

1. [Prerequisites & Environment Setup](#1-prerequisites--environment-setup)
2. [Install](#2-install)
3. [Prepare Your Data](#3-prepare-your-data)
4. [Run BiSemAx — Basic Workflow](#4-run-bisemax--basic-workflow)
5. [Understanding a SignedLayer](#5-understanding-a-signedlayer)
6. [Advanced Options](#6-advanced-options)
7. [Seeding Axes Toward a Concept](#7-seeding-axes-toward-a-concept)
8. [Reading the Spectrum](#8-reading-the-spectrum)
9. [Exporting Results](#9-exporting-results)
10. [Standalone Components](#10-standalone-components)
11. [End-to-End Example Script](#11-end-to-end-example-script)

---

## 1. Prerequisites & Environment Setup

**Python version:** 3.9 or newer.

```bash
python3 -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

PyTorch + the sentence-transformer model download automatically on first use.

---

## 2. Install

```bash
git clone https://github.com/eseohe/bisemax.git
cd bisemax
pip install -r requirements.txt
pip install -e .
```

This installs `numpy`, `scikit-learn`, `torch`, `sentence-transformers`, plus notebook/plotting tools, and makes `bisemax` importable from anywhere.

---

## 3. Prepare Your Data

BiSemAx expects a **list of raw text strings** (or a single string).

```python
documents = [
    "The James Webb Space Telescope captured infrared images of distant galaxies.",
    "NASA's Perseverance rover found organic molecules in Jezero Crater on Mars.",
    "CRISPR gene editing treated sickle cell disease in a landmark clinical trial.",
]
```

Load from files:

```python
import glob
docs = [open(f, encoding="utf-8").read() for f in sorted(glob.glob("data/*.txt"))]
```

By default each document is split into sentences (the `unit="sentence"` basis). Each sentence becomes one row of the matrix BiSemAx decomposes. A single long text (e.g. a whole novel) is equally valid input — just pass the string.

---

## 4. Run BiSemAx — Basic Workflow

```python
from bisemax import BiSemAx

model = BiSemAx(n_layers=6)
model.fit(documents)

for layer in model.layers_:
    print(layer.label, round(layer.var_explained, 4))
    print("  +", [w for w, _ in layer.positive])
    print("  -", [w for w, _ in layer.negative])
```

`fit` returns `self`, so you can chain `BiSemAx(n_layers=6).fit(docs)`. Use `fit_transform(docs)` to get `layers_` directly.

---

## 5. Understanding a SignedLayer

Each layer is a `SignedLayer`:

| Attribute | Meaning |
|---|---|
| `index` / `label` | 0-based position / `"Layer N"`. |
| `var_explained` | Fraction of variance the axis explains. |
| `positive` | `[(word, score), ...]` for the positive pole (score ≥ 0). |
| `negative` | `[(word, score), ...]` for the negative pole (score ≤ 0). |
| `positive_sentences` | Exemplar sentences loading most on the + pole. |
| `negative_sentences` | Exemplar sentences loading most on the − pole. |
| `axis` | The unit axis vector `v`. |
| `seeded` / `lam` | Whether/how strongly the layer was seeded. |
| `keywords` | Both poles merged, ranked by `|score|`. |

```python
L = model.get_layer(0)
print(L.positive[:5])
print(L.negative[:5])
print(L.positive_sentences[0])
```

A bipolar axis puts two senses in tension: the positive and negative poles are the words that pull hardest in opposite directions along that axis.

---

## 6. Advanced Options

```python
model = BiSemAx(
    n_layers=8,
    model_name="all-MiniLM-L6-v2",  # any sentence-transformers model
    centering="uncentered",          # or "centered"
    top_n_keywords=12,               # words per pole per layer
    top_n_sentences=5,               # exemplar sentences per pole
    diversity_threshold=0.6,         # MMR de-duplication cutoff
    unit="sentence",                 # or "document" (one row per document)
    min_sentence_chars=15,           # drop very short sentences
    max_sentences=3000,              # cap basis size for speed
    clean_vocabulary=True,           # drop filler/markup tokens
    device=None,                     # "cuda" / "cpu" / None=auto
)
```

**`unit`** — `"sentence"` builds the basis from sentences across all documents (best for layered *within-corpus* meaning). `"document"` embeds each document as a single row (best when documents are short and each is its own unit).

**`centering`** — see the table in the README. Uncentered makes layer 1 the dominant shared field; centered makes every layer a residual around the corpus mean.

### Cleaning the data (as in the experiments)

BiSemAx cleans the vocabulary in two stages, both configurable:

1. **`clean_vocabulary=True`** (default) — token-level cleaning via `aggressive_clean`: drops markup artifacts (`http`, `amp`, `x200b`, …), narrative filler (`really`, `think`, `thing`, …), non-alphabetic tokens, and tokens shorter than 3 characters.

2. **`prune_vocabulary=True`** (off by default) — the extra vocabulary pruning used in the experiments, via `clean_word_list`. It drops tokens that are non-ASCII, below `min_freq` total occurrences, present in fewer than `min_df` documents, longer than `max_word_len` characters, or obvious concatenations:

```python
model = BiSemAx(
    n_layers=6,
    prune_vocabulary=True,   # turn on experiment-style pruning
    min_freq=2,              # >= 2 total occurrences
    min_df=3,                # appears in >= 3 documents
    max_word_len=15,
    ascii_only=True,
)
model.fit(documents)
```

`prune_vocabulary` is off by default because `min_df=3` would wipe out a tiny corpus. Turn it on for real corpora (reviews, news, poems) to reproduce the experiment setup. You can also run the cleaners standalone:

```python
from bisemax import aggressive_clean, build_vocabulary, document_frequencies, clean_word_list

vocab, counts = build_vocabulary("\n".join(documents), clean=True)
doc_freq = document_frequencies(documents)
vocab = clean_word_list(vocab, counts, min_freq=2, min_df=3, max_len=15, doc_freq=doc_freq)
```

---

## 7. Seeding Axes Toward a Concept

Tilt a layer toward a concept defined by a few seed words:

```python
seeds = (["joy", "hope", "delight"], ["grief", "despair", "sorrow"])
model = BiSemAx(n_layers=5)
model.fit(documents, seeds=seeds, lam=1.0)   # seed every layer with the same concept
```

Seed specific layers only:

```python
model.fit(
    documents,
    seeds={0: (["war", "battle"], ["peace", "calm"]),
           2: (["body", "flesh"], ["mind", "spirit"])},
    lam={0: 1.0, 2: 0.5},
)
```

- `lam = 0` → pure variance (unsupervised axis).
- `lam → ∞` → the seed direction itself (SemAxis / POLAR behaviour).
- `0 < lam < ∞` → highest-variance direction tilted toward the seed.

Seed words need **not** be in the corpus vocabulary; they are encoded on demand. The positive pole is oriented toward the positive seed words.

---

## 8. Reading the Spectrum

After fitting, BiSemAx summarises how variance spreads across layers:

```python
print(model.spectrum_)             # [var_explained per layer]
print(model.participation_ratio_)  # (Σλ)² / Σλ² — high = evenly spread
print(model.decay_constant_)       # slope of exp fit to λ(rank); small = flat
```

A high participation ratio (near `n_layers`) and a small decay constant indicate the corpus sustains many comparably-sized layers of meaning rather than collapsing into one dominant field.

---

## 9. Exporting Results

```python
# Nested dict, JSON-serialisable
payload = model.to_dict(name="my_corpus")

# Write directly to disk
model.to_json("results.json", name="my_corpus")

# Include the raw axis vectors too
big = model.to_dict(include_axis=True)
```

---

## 10. Standalone Components

The pieces work independently if you already have embeddings.

```python
import numpy as np
from bisemax import (
    SentenceEmbedder, extract_signed_layers, top_axis, deflate,
    split_sentences, build_vocabulary,
)

text = open("novel.txt", encoding="utf-8").read()
sents = split_sentences(text, min_chars=15)
vocab, counts = build_vocabulary(text, clean=True)

emb = SentenceEmbedder("all-MiniLM-L6-v2")
S = emb.encode(sents)          # (n_sent, d), L2-normalised
W = emb.encode(vocab)          # (n_word, d), L2-normalised

layers = extract_signed_layers(S, vocab, W, sentences=sents, n_layers=6)

# Peeling primitives by hand:
v, var = top_axis(S, centering="uncentered")
S_peeled = deflate(S, v)
```

---

## 11. End-to-End Example Script

```python
"""Extract and print signed layers from a directory of text files."""
import glob
from bisemax import BiSemAx

docs = [open(f, encoding="utf-8").read() for f in sorted(glob.glob("data/*.txt"))]

model = BiSemAx(n_layers=6, centering="uncentered", top_n_keywords=10)
model.fit(docs)

print(model.summary())
model.to_json("signed_layers.json", name="corpus")
print("participation ratio:", round(model.participation_ratio_, 3))
```
