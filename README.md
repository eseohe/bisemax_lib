# BiSemAx — Bipolar Semantic Axes

BiSemAx extracts **signed layers** of meaning from a corpus. Each layer is a *bipolar semantic axis* — the leading principal direction of a sentence-embedding matrix. Words project onto that axis with a **signed** score, so every layer is reported as two opposing poles (a positive pole and a negative pole) together with the exemplar sentences that anchor each side. Iteratively extracting the top axis and *peeling it away* (deflation) yields a stack of orthogonal signed layers, ordered by how much variance each one still carries.

This operationalises a simple question — *how many separable layers of meaning does a text carry, and what tension does each one hold?* — without ever labelling those layers by hand.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/eseohe/bisemax.git
cd bisemax

# Install dependencies
pip install -r requirements.txt

# Install BiSemAx in editable mode
pip install -e .
```

---

## Quick Start

```python
from sklearn.datasets import fetch_20newsgroups
from bisemax import BiSemAx

# Any list of raw text documents works as a corpus.
docs = fetch_20newsgroups(subset="all", remove=("headers", "footers", "quotes")).data[:500]

# Peel 6 signed layers from the corpus.
model = BiSemAx(n_layers=6)
model.fit(docs)

for layer in model.layers_:
    print(f"\n{layer.label}  (var={layer.var_explained:.4f})")
    print("  + pole:", [w for w, _ in layer.positive])
    print("  - pole:", [w for w, _ in layer.negative])

print("\nparticipation ratio:", model.participation_ratio_)
print(model.summary())
```

Each entry in `model.layers_` is a `SignedLayer` with `.positive` / `.negative` keyword lists (`(word, score)` tuples), `.positive_sentences` / `.negative_sentences` exemplars, `.var_explained`, and the raw `.axis` vector.

---

## Seeding a layer toward a concept

BiSemAx is unsupervised by default, but any layer can be *tilted* toward a concept you supply as a few positive and negative seed words. The axis becomes the highest-variance direction that also aligns with `mean(pos) − mean(neg)`; `lam` controls how hard it tilts (`0` = pure variance, large `lam` → the seed direction itself).

```python
model = BiSemAx(n_layers=5)
model.fit(
    docs,
    seeds={0: (["joy", "hope"], ["grief", "despair"])},  # seed only layer 0
    lam={0: 1.0},
)
```

Pass a single `(pos, neg)` tuple to seed *every* layer with the same concept, or a `{layer_index: (pos, neg)}` dict to seed specific layers (unseeded layers fall back to pure variance).

---

## API Overview

| Symbol | Description |
|---|---|
| `BiSemAx` | Main estimator. Embeds a corpus, peels signed layers, exposes `layers_`, `spectrum_`, `participation_ratio_`. |
| `SignedLayer` | One bipolar axis: `positive` / `negative` poles, exemplar sentences, `var_explained`, `axis`. |
| `extract_signed_layers` | Functional core operating directly on embedding matrices. |
| `SentenceEmbedder` | Lazy, L2-normalising sentence-transformers wrapper. |
| `top_axis`, `deflate` | Peeling primitives (uncentered or centered PCA). |
| `seed_axis`, `seeded_top_axis` | Seed-direction construction and the tilted-covariance axis. |
| `participation_ratio`, `decay_constant` | Spectrum summaries describing how variance spreads across layers. |
| `split_sentences`, `build_vocabulary` | Sentence splitting and vocabulary building. |
| `aggressive_clean`, `clean_word_list`, `document_frequencies` | Data cleaning — token-level filler/markup removal and frequency/document-frequency/length vocabulary pruning (the cleaning used in the experiments). |

---

## Centering conventions

| `centering=` | Behaviour |
|---|---|
| `"uncentered"` (default) | PCA on the raw L2-normalised matrix; the data are never globally de-meaned between layers, so layer 1 is the dominant *shared* semantic field. |
| `"centered"` | The matrix is mean-centered before each PCA fit; the axis is the principal direction of the centered data. Deflation still operates on the original matrix. |

```python
model = BiSemAx(n_layers=6, centering="centered")
```

---

## Notebooks

| Notebook | Description |
|---|---|
| `notebooks/01_quickstart.ipynb` | Load a corpus, fit `BiSemAx`, print signed layers and the spectrum. |

---

## Citation

BiSemAx implements the bipolar / signed eigen-peeling described in the Bipolar Semantic Axes and Eigen-Peeling drafts. Citation information will be posted here when the papers are published.

---

## License

MIT License
