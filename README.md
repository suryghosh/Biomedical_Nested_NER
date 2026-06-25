# BLR-LHBN: Nested NER via Bidirectional Local Hypergraphs and Graph Interaction

A nested Named Entity Recognition model for biomedical text (GENIA dataset), built on top of
LHBN (Local Hypergraph Bidirectional Network) with three added modules to fix its main
weaknesses.

## Why this exists

Biomedical text often has entities inside other entities — e.g. "T cell" inside
"human T cell". Most NER models assume entities don't overlap, so they miss this. LHBN handles
nesting efficiently but has noisy boundary detection and no way for nested entities to share
information. This project adds fixes for both.

## Architecture

```mermaid
flowchart TD
    A[Input sentence] --> B["Shared Encoder<br/>BioBERT + Word2Vec + POS + Char-CNN + BiLSTM"]
    B --> C[Boundary Proposer]
    B --> D[Biaffine Verifier]
    C --> E[Boundary Refinement]
    D --> E
    E --> F["Bidirectional Hypergraph Builder<br/>LHBN core"]
    F --> G[Graph Interaction Module]
    D -.-> H[Learned Fusion]
    G --> H
    H --> I[Final entities]

    style A fill:#2b2b2b,color:#fff,stroke:#000
    style B fill:#1f6f54,color:#fff,stroke:#0d3d2e,stroke-width:2px
    style C fill:#2e7d32,color:#fff,stroke:#1b4d20,stroke-width:2px
    style D fill:#c0392b,color:#fff,stroke:#7b241c,stroke-width:2px
    style E fill:#b8860b,color:#fff,stroke:#7a5a06,stroke-width:2px
    style F fill:#283593,color:#fff,stroke:#171c5e,stroke-width:2px
    style G fill:#00796b,color:#fff,stroke:#004d40,stroke-width:2px
    style H fill:#8e24aa,color:#fff,stroke:#5c1a6e,stroke-width:2px
    style I fill:#2b8a3e,color:#fff,stroke:#1b5e20,stroke-width:2px
```

### How the modules connect

The pipeline is sequential — each module's output feeds directly into the next, and two modules
(BBV and the Hypergraph Builder) feed two places at once, which is why the diagram has a branch
and a cross-link.

### 1. Shared Encoder
Takes the raw sentence and turns each token into a single rich vector by combining four signal
types: BioBERT's contextual meaning, Word2Vec's general word similarity, the token's POS tag,
and character-level patterns (useful for unfamiliar biomedical words). These are concatenated
and passed through a BiLSTM so each token's vector also reflects its neighbors.
`hᵢ = BiLSTM(zᵢ, hᵢ₋₁)` where `zᵢ = t_lm ⊕ t_w2v ⊕ t_pos ⊕ t_char`
→ Output `H` (one vector per token) is sent to **both** the Boundary Proposer and the Biaffine
Verifier — they each look at the same encoded sentence from a different angle.

### 2. Boundary Proposer
Looks at each token in `H` on its own and asks "could this be the start or end of an entity?"
It's deliberately tuned to be over-generous (high recall) rather than strict, because missing a
real boundary here means losing that entity for good — later modules can filter wrong guesses,
but they can't add back boundaries that were never proposed.
`pᵢ = sigmoid(FFN(hᵢ))`, trained with focal loss
→ Output: a list of candidate start tokens and candidate end tokens, passed to Boundary
Refinement.

### 3. Biaffine Verifier (BBV)
Runs in parallel with the proposer, also reading from `H`. Instead of scoring tokens one at a
time, it scores every (start, end) *pair* together, asking "if I start here and end there, does
that look like a real entity?" This catches mistakes the proposer can't see on its own — e.g. a
token that looks like a plausible start in isolation but has no sensible partner end nearby.
`r(i,j) = s(i)ᵀ·U⁽¹⁾·e(j) + U⁽²⁾(s(i)⊕e(j)) + b`, `S_bnd(i,j) = softmax(r(i,j))`
→ Output: a full grid of pair scores `S_bnd`. This feeds Boundary Refinement now, and is held
onto for later use in Learned Fusion (the dotted line in the diagram).

### 4. Boundary Refinement (BRM)
Takes the proposer's candidate boundaries and the verifier's pair scores, and makes small
corrections — shifting a boundary left or right by a token or two if it looks slightly
misplaced (e.g. landing on a comma instead of the word next to it).
`t = W₂·GELU(W₁·h_reg + b₁) + b₂`, adjusted index `î = l + round(t)`
→ Output: cleaned-up boundary candidates, now ready to be turned into actual entities.

### 5. Bidirectional Hypergraph Builder (LHBN core)
For each refined boundary, this grows an entity outward by reading the sentence with an LSTM —
once left-to-right (forward) and once right-to-left (backward) — starting from that boundary
token. Each direction independently decides where the entity ends and what type it is.
LSTM initialized with the boundary's embedding `t_b`; tag path `B → I* → E_cls` decoded via DFS
→ Output: two sets of candidate entities (`E^f` from the forward pass, `E^b` from the backward
pass), sent to the Graph Interaction Module.

### 6. Graph Interaction (GIM)
This is where nesting actually gets handled. It connects all the candidate entities from step 5
into a graph — tokens that belong to the same entity are linked — then runs a small GCN over
that graph so information flows between connected entities. This lets an inner entity (e.g.
"T cell") pass a signal to the outer entity containing it (e.g. "human T cell"), which the
hypergraph builder alone has no way to do.
`fᵢ = ReLU(Σ W_f·hⱼ + b_f)` over entity graph `Gᵉ`; `H_new = (W_r·h + b_r) + f`
→ Output: `H_new`, an enhanced version of the token embeddings that now carries cross-entity
context, sent to Learned Fusion.

### 7. Learned Fusion (LDF)
Brings everything together. For each candidate entity, it has three opinions to weigh: the
forward score, the backward score, and the BBV's independent pair score (carried over from
step 3). Instead of just averaging the three, it learns how much to trust each one per case —
so when forward and backward disagree, the verifier's score can act as a tie-breaker.
`v = [pᶠ ; pᵇ ; S_bnd]`, `a = softmax(W_a·v + b_a)`, `pᵒᵘᵗ = a·v`
→ Output: the final list of entities with labels and confidence scores.

## Results (GENIA test set)

| Metric | Score |
|---|---|
| Precision | 71.96% |
| Recall | 80.85% |
| F1 | 76.15% |
| Grid Accuracy | 99.99% |

**By entity type:**

| Type | Precision | Recall | F1 |
|---|---|---|---|
| DNA | 70.70 | 78.72 | 74.50 |
| Protein | 73.36 | 83.55 | 78.13 |
| Cell Type | 65.93 | 77.34 | 71.18 |
| Cell Line | 72.41 | 72.95 | 72.68 |
| RNA | 80.58 | 79.05 | 79.81 |

**By nesting type:**

| Type | F1 |
|---|---|
| Standard | 75.49 |
| Flat | 72.98 |
| Nested | 31.77 |

Nested-entity F1 is much lower than flat-entity F1. This is the main known weakness — see
Limitations below.

## Setup

This repo includes the full training notebook (`blr_lhbn_kaggle_t4.ipynb`), built to run
cell-by-cell on a Kaggle T4 GPU.

**Option 1 — Run on Kaggle (recommended):**
1. Clone or download this repo
2. Go to [kaggle.com/code](https://www.kaggle.com/code) → **New Notebook**
3. Upload `blr_lhbn_kaggle_t4.ipynb` (File → Import Notebook)
4. Turn on GPU: **Settings → Accelerator → GPU T4 x2**
5. Add the GENIA dataset via **Add Data**, or run the data-prep cell if included
6. Run all cells in order

**Option 2 — Run locally:**
```bash
git clone https://github.com/<your-username>/blr-lhbn.git
cd blr-lhbn
pip install -r requirements.txt
jupyter notebook blr_lhbn_kaggle_t4.ipynb
```
Note: the notebook assumes a CUDA GPU. On CPU-only machines, training will be very slow.

## Training

Training happens inside the notebook itself, using mixed precision and gradient accumulation
to fit on a single T4's 16GB VRAM. Open `blr_lhbn_kaggle_t4.ipynb` and run the training cells
in order — no separate script needed.

## Evaluation

Evaluation cells are included at the end of the notebook and print precision, recall, F1, and
grid accuracy on the test split — broken down by entity type and nesting type.

## Inference

Run the inference cell at the end of the notebook on any sentence:

```python
text = "The cloning of murine TCF-1, its French counterpart"
entities = model.predict(text)
# [("murine TCF-1", "DNA"), ("TCF-1", "DNA"), ("its French counterpart", "protein")]
```

## Limitations

- **Nested entities are still hard** (F1: 31.77). Long spans cause the LSTM hypergraph builder
  to lose context before reaching the far boundary.
- **Rare entity types** (RNA, Cell Line) have less training data, which shows in lower scores
  compared to Protein.
- Ablation results (effect of removing each module) have not been measured on this codebase yet
  — they're planned but not run.

## Future work

- Try PubMedBERT as an alternative encoder
- Add a CRF decoding layer
- Test on other nested-NER datasets (e.g. ACE2004/2005)
- Handle documents longer than BERT's 512-token limit


## Acknowledgements

Built on ideas from **BioBERT**, the **GENIA** corpus, **LHBN**, and **BiFlaG**.

## License

MIT
