# VCPI Drug-seq Transcriptomic Response Prediction

Submission for the **AIxBio Builder Hackathon** (Boston Seaport, May 30 2026) — Ginkgo Bioworks VCPI core track: *Build a Virtual Cell*.

**Leaderboard score: wMSE 0.4573** (vs. per-gene mean baseline 0.5536)

---

## The Task

Given a drug compound's chemical structure (SMILES), predict the mean `log2(CPM+1)` gene expression it induces in THP-1 cells after 24 hours at 10 µM — across 12,995 scored genes — for compounds never seen during training.

---

## Model Architecture

![Architecture Diagram](model_architecture.svg)

A **gene-query cross-attention** model with two parallel prediction pathways, trained to predict the *delta over the DMSO vehicle control baseline* rather than raw expression.

```
SMILES
  ↓
Morgan Fingerprint (ECFP4, 2048 bits) + MACCS keys (167 bits) + PhysChem (10 descriptors)
  ↓
  ├──→  Low-rank Gene Programs (64 programs)  ──→ delta_lin  (compounds × genes)
  │         compound → program activations × gene loadings
  │
  └──→  Cross-Attention (16 tokens, 4 heads, d=192)  ──→ delta_attn  (compounds × genes)
            each gene queries compound context tokens independently
                ↓
expression = DMSO_baseline + delta_lin + delta_attn   (clipped ≥ 0)
```

### Key design decisions

- **Residual over baseline** — an untrained model already predicts the DMSO control mean; training only learns the drug-induced perturbation
- **Gene programs** — 64 latent biological programs (analogous to NMF/PCA) capture co-regulated gene modules that move together under drug treatment
- **Per-gene cross-attention** — each gene has a learnable query vector, letting different genes focus on different chemical features of the same compound
- **Heteroscedastic uncertainty** — a second head predicts log-variance per (gene, compound), used as a training regularizer
- **Mejia-weighted loss** — trained directly on the contest metric, upweighting genes most differentially expressed per compound

---

## Training

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| LR schedule | Cosine annealing |
| Dropout | 0.4 |
| Weight decay | 0.001 |
| Epochs | 60 |
| Early stopping patience | 10 |
| Gene subsampling per step | 3072 |
| Batch size | 32 compounds |

Training data: three VCPI releases (`tvc-bhr-009`, `tvc-kdl-010`, `tvc-qnu-012`) — ~14,000 THP-1 compounds at 10 µM, 24h.

---

## Results

| Model | wMSE |
|---|---|
| Per-gene mean baseline | 0.5536 |
| **Our model (leaderboard)** | **0.4573** |
| Our model (self-score) | 0.4344 |

---

## Usage

```bash
# Install dependencies
pip install torch rdkit scikit-learn pandas numpy pyarrow
pip install git+https://github.com/virtualcell-vcpi/vcpi-client.git
pip install git+https://github.com/virtualcell-vcpi/vcpi-prediction-contest-2026.git

# Set token
export TVC_TOKEN="your-token"

# Prep data + train + submit in one go
python vcpi_attention_solution.py all --epochs 60

# Or step by step
python vcpi_attention_solution.py prep
python vcpi_attention_solution.py train --epochs 60
python vcpi_attention_solution.py submit
```

---

## Team

- Nicholas Adrogue
- Karthik Godugolla

AIxBio Builder Hackathon · Boston Seaport · May 30, 2026
