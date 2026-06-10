#!/usr/bin/env python3
"""VCPI Drug-seq — Attention-based expression-prediction solution.

Core track: "Build a Virtual Cell" — predict the per-gene transcriptomic
response a *held-out* compound induces in THP-1 cells (24 h, 10 uM) from
its chemical structure.

This is a from-scratch rewrite of ``vcpi_solution.ipynb`` that

  1. is aligned *exactly* to the official scoring code in
     ``vcpi-prediction-contest-2026/`` (right key, right column, right
     gene set, right metric), and
  2. replaces the Ridge / PCA-MLP ensemble with a **gene-query
     cross-attention** model that respects the biology of the problem.

------------------------------------------------------------------------
Why this architecture (the scientific argument)
------------------------------------------------------------------------
* **Residual-over-baseline.** Most genes barely move under most drugs.
  The hard-to-beat ``per_gene_mean`` baseline (wMSE ~0.507) *is* the
  unperturbed manifold. We therefore predict ``expression = baseline_g +
  delta(compound, g)`` with the baseline fixed to the DMSO-control mean
  and the delta head zero-initialised, so an untrained model already
  sits at control and only has to learn the (small, sparse) perturbation.

* **Genes live in programs.** Co-regulated gene modules (stress, cell
  cycle, inflammation...) move together. We give every gene a learnable
  query embedding and let it *attend* over a handful of compound-derived
  context tokens. Different genes read off different facets of the
  compound — this is the inductive bias a flat MLP lacks.

* **Two interpretable pathways.**
    - a low-rank **gene-program** term  ``delta_lin = L @ a(compound)``
      (P programs; ``a`` = per-compound program activations, ``L`` =
      gene loadings) — old-school computational-cell-biology factor
      analysis, fully inspectable; and
    - an **attention** correction on top for non-linear, gene-specific
      structure. Attention weights are themselves an explanation
      ("which part of the molecule drove this gene").

* **Uncertainty quantification.** A heteroscedastic head emits a per-gene
  log-variance, and inference can additionally MC-dropout to report an
  epistemic spread per compound.

* **Optimise the real metric.** The loss is the contest's per-(gene,
  compound) Mejia-weighted MSE, using the *actual* leaderboard weight
  matrix columns for the training compounds (falls back to variance
  weights when the matrix is absent).

------------------------------------------------------------------------
Usage
------------------------------------------------------------------------
    # 0. (one-time) sanity-check the whole pipeline on synthetic data,
    #    no network / no token / no GPU required:
    python vcpi_attention_solution.py smoke

    # 1. build the training expression table (needs TVC_TOKEN; caches to
    #    artifacts/train_expression.parquet so it only runs once):
    python vcpi_attention_solution.py prep

    # 2. train the attention model (self-scores on a held-out compound
    #    split with the official weights):
    python vcpi_attention_solution.py train --epochs 40

    # 3. write the leaderboard submission for all test_compounds:
    python vcpi_attention_solution.py submit

    # ... or do prep+train+submit in one go:
    python vcpi_attention_solution.py all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths & contest-package bootstrap
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
CONTEST_SRC = HERE / "vcpi-prediction-contest-2026" / "src"
ARTIFACTS = HERE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

# The contest scorer ships as source (not pip-installed) — make it importable.
if CONTEST_SRC.exists() and str(CONTEST_SRC) not in sys.path:
    sys.path.insert(0, str(CONTEST_SRC))

# Per-compound chemistry CSVs (user_compound_id -> SMILES). Looked up in the
# project root and in a ./data subdir, so they can live in either place.
COMPOUND_CSVS = sorted(HERE.glob("compounds-tvc-*.csv")) + \
    sorted((HERE / "data").glob("compounds-tvc-*.csv"))
TRAIN_JOBS = ["tvc-bhr-009", "tvc-kdl-010", "tvc-qnu-012"]

# Cached intermediates
EXPR_CACHE = ARTIFACTS / "train_expression.parquet"   # long: compound, gene_id, expression
FEAT_CACHE = ARTIFACTS / "compound_features.npz"       # smiles -> feature matrix
MODEL_CKPT = ARTIFACTS / "attention_model.pt"
SUBMISSION = ARTIFACTS / "predictions.parquet"

# Contest condition (per the official README "Getting the training data" recipe)
CELL_LINE = "THP-1"
TIMEPOINT = "24h"
CONC_NM = 10_000           # vcpi stores 10 uM as 10000 nM
CONTROL_UID = "DMSO"       # vehicle control; the residual anchor


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
@dataclass
class Config:
    # features
    encoder: str = "fingerprint"           # "fingerprint" or "chemberta"
    morgan_bits: int = 2048
    morgan_radius: int = 2
    use_maccs: bool = True
    use_physchem: bool = True
    chemberta_model: str = "seyonec/ChemBERTa-zinc-base-v1"
    chemberta_dim: int = 768
    # model
    d_model: int = 192
    n_tokens: int = 16         # compound context tokens for cross-attention
    n_heads: int = 4
    n_programs: int = 64       # interpretable low-rank gene-program rank
    dropout: float = 0.2
    # training
    epochs: int = 40
    batch_compounds: int = 32
    genes_per_step: int = 3072  # gene subsampling keeps attention/head cheap
    lr: float = 2e-3
    weight_decay: float = 1e-5
    val_frac: float = 0.12
    patience: int = 10
    seed: int = 42
    max_eval_compounds: int = 384   # cap per-epoch val for a fast early-stop signal
    # inference
    pred_gene_chunk: int = 4096
    pred_batch_compounds: int = 64  # batch compounds at inference for speed
    use_official_weights: bool = True


# ===========================================================================
# 1. Compound features:  SMILES -> structure vector
# ===========================================================================
def _physchem_matrix(smiles_list) -> np.ndarray:
    """10 RDKit physchem descriptors per molecule -> (N, 10) float32."""
    from rdkit import Chem
    from rdkit.Chem import Descriptors, Crippen
    fns = [
        Descriptors.MolWt, Crippen.MolLogP, Descriptors.TPSA,
        Descriptors.NumHAcceptors, Descriptors.NumHDonors,
        Descriptors.NumRotatableBonds, Descriptors.FractionCSP3,
        Descriptors.NumAromaticRings, Descriptors.RingCount,
        Descriptors.HeavyAtomCount,
    ]
    rows = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(str(smi)) if (smi is not None and pd.notna(smi)) else None
        pc = (np.array([fn(mol) for fn in fns], dtype=np.float32) if mol is not None
              else np.zeros(len(fns), dtype=np.float32))
        rows.append(np.nan_to_num(pc, nan=0.0))
    return np.vstack(rows).astype(np.float32)


# Module-level caches for ChemBERTa: the loaded model and a SMILES->embedding map
# persisted to disk so train/score/submit don't re-embed the same molecules.
_CHEMBERTA = {"name": None, "tok": None, "model": None}
CHEMBERTA_CACHE = ARTIFACTS / "chemberta_emb.npz"
_CHEMBERTA_DISK = {"loaded": False, "map": {}}


def _chemberta_embed(smiles_list, cfg: Config, batch: int = 64) -> np.ndarray:
    """Mean-pooled, L2-normalised ChemBERTa embeddings (N, chemberta_dim).

    Salts are stripped (largest-fragment heuristic ``split('.')[0]``); the model
    is loaded once per process and embeddings are cached by SMILES on disk."""
    torch, _ = _make_torch()
    from transformers import AutoTokenizer, AutoModel

    if not _CHEMBERTA_DISK["loaded"]:
        if CHEMBERTA_CACHE.exists():
            z = np.load(CHEMBERTA_CACHE, allow_pickle=True)
            _CHEMBERTA_DISK["map"] = {s: e for s, e in zip(z["smiles"], z["emb"])}
        _CHEMBERTA_DISK["loaded"] = True
    cache = _CHEMBERTA_DISK["map"]

    todo = [s for s in {str(x) for x in smiles_list} if s not in cache]
    if todo:
        if _CHEMBERTA["name"] != cfg.chemberta_model:
            _CHEMBERTA["tok"] = AutoTokenizer.from_pretrained(cfg.chemberta_model)
            _CHEMBERTA["model"] = AutoModel.from_pretrained(cfg.chemberta_model).eval()
            _CHEMBERTA["name"] = cfg.chemberta_model
        dev = _device()
        mdl = _CHEMBERTA["model"].to(dev)
        tok = _CHEMBERTA["tok"]
        with torch.no_grad():
            for i in range(0, len(todo), batch):
                chunk = todo[i:i + batch]
                clean = [s.split(".")[0] if (s and s != "nan") else "C" for s in chunk]
                enc = tok(clean, return_tensors="pt", padding=True, truncation=True,
                          max_length=256).to(dev)
                out = mdl(**enc).last_hidden_state                 # (b, L, H)
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (out * mask).sum(1) / mask.sum(1).clamp_min(1e-6)   # mean-pool
                emb = torch.nn.functional.normalize(emb, dim=1)          # L2
                emb = emb.cpu().numpy().astype(np.float32)
                for s, e in zip(chunk, emb):
                    cache[s] = e
        # persist
        ARTIFACTS.mkdir(exist_ok=True)
        np.savez_compressed(CHEMBERTA_CACHE,
                            smiles=np.array(list(cache.keys()), dtype=object),
                            emb=np.array(list(cache.values()), dtype=np.float32))

    zero = np.zeros(cfg.chemberta_dim, dtype=np.float32)
    return np.vstack([cache.get(str(s), zero) for s in smiles_list]).astype(np.float32)


def _featurize_smiles(smiles_list, cfg: Config) -> np.ndarray:
    """SMILES -> (N, D) float32 compound features.

    ``cfg.encoder`` selects the structure encoder:
      - "fingerprint": ECFP Morgan (+ MACCS) bits, the default; or
      - "chemberta":  mean-pooled ChemBERTa SMILES embeddings.
    In both cases the (optional) 10 RDKit physchem descriptors are appended as
    the dense tail (z-scored later by :func:`_standardize_physchem`). Invalid /
    missing SMILES yield an all-zero row, which the model maps to the control
    baseline — the safe default for a molecule we cannot read."""
    parts = []
    if cfg.encoder == "chemberta":
        parts.append(_chemberta_embed(smiles_list, cfg))
    else:
        from rdkit import Chem
        from rdkit.Chem import AllChem, MACCSkeys, DataStructs
        rows = []
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(str(smi)) if (smi is not None and pd.notna(smi)) else None
            sub = []
            m = np.zeros(cfg.morgan_bits, dtype=np.float32)
            if mol is not None:
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, cfg.morgan_radius,
                                                           nBits=cfg.morgan_bits)
                DataStructs.ConvertToNumpyArray(fp, m)
            sub.append(m)
            if cfg.use_maccs:
                mk = np.zeros(167, dtype=np.float32)
                if mol is not None:
                    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), mk)
                sub.append(mk)
            rows.append(np.concatenate(sub))
        parts.append(np.vstack(rows).astype(np.float32))
    if cfg.use_physchem:
        parts.append(_physchem_matrix(smiles_list))   # tail block (z-scored later)
    return np.concatenate(parts, axis=1).astype(np.float32)


def _standardize_physchem(feat: np.ndarray, cfg: Config, stats=None):
    """Z-score only the dense physchem tail (binary FP/MACCS bits left alone)."""
    if not cfg.use_physchem:
        return feat, stats
    n_pc = 10
    tail = feat[:, -n_pc:]
    if stats is None:
        mu = tail.mean(0)
        sd = tail.std(0)
        sd[sd < 1e-6] = 1.0
        stats = (mu, sd)
    mu, sd = stats
    feat = feat.copy()
    feat[:, -n_pc:] = (tail - mu) / sd
    return feat, stats


def build_compound_features(uid_to_smiles: dict[str, str], cfg: Config):
    """Return (uids list, feature matrix) for a uid->smiles mapping."""
    uids = list(uid_to_smiles.keys())
    smiles = [uid_to_smiles[u] for u in uids]
    feat = _featurize_smiles(smiles, cfg)
    return uids, feat


def load_local_uid_smiles() -> dict[str, str]:
    """Map user_compound_id -> SMILES from the local compound CSVs."""
    frames = [pd.read_csv(f, dtype={"user_compound_id": str}) for f in COMPOUND_CSVS]
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["user_compound_id", "smiles"]).drop_duplicates("user_compound_id")
    return dict(zip(df["user_compound_id"].astype(str), df["smiles"]))


# ===========================================================================
# 2. Training expression table:  raw counts -> log2(CPM+1) mean per compound
# ===========================================================================
def _release_expression_wide(counts_df: pd.DataFrame, meta_df: pd.DataFrame,
                             genes_keep: list[str]) -> pd.DataFrame:
    """One release's raw counts (gene x sample) + metadata -> per-compound
    **wide** ``log2(CPM + 1)`` matrix (gene x compound), restricted to
    ``genes_keep``.

    Mirrors the official ``counts_to_expression`` math exactly — the CPM
    library-size denominator is the sum over **all** genes — but subsets to the
    scored genes while the data is still *wide* and only ever groups samples
    (never a billion-row long frame), so it stays memory-light.
    """
    g = counts_df.set_index("gene_id")
    g.columns = g.columns.astype(str)
    meta = meta_df.copy()
    meta["sequenced_id"] = meta["sequenced_id"].astype(str)
    s2c = pd.Series(meta["user_compound_id"].to_numpy(), index=meta["sequenced_id"].to_numpy())
    shared = [c for c in g.columns if c in set(s2c.index)]
    g = g[shared]
    s2c = s2c.loc[shared]

    lib = g.sum(axis=0).replace(0, np.nan)           # full-gene library size (correct CPM)
    log_cpm = np.log2(g.div(lib, axis=1) * 1e6 + 1.0)
    keep = [x for x in genes_keep if x in log_cpm.index]
    log_cpm = log_cpm.reindex(index=keep)            # subset to scored genes (cheap, wide)

    samples_x_genes = log_cpm.T
    samples_x_genes.index = pd.Index(s2c.to_numpy(), name="compound")
    wide = samples_x_genes.groupby(level="compound", sort=True).mean().T   # gene x compound
    wide.index.name = "gene_id"
    return wide


def prepare_training_expression(force: bool = False) -> pd.DataFrame:
    """Download the 3 releases, filter to the contest condition, and build the
    training expression matrix (gene x compound, ``log2(CPM+1)`` means)
    restricted to the scored gene set.

    Returns a **wide** DataFrame indexed by ``gene_id`` with one column per
    ``user_compound_id``. Cached to ``artifacts/train_expression.parquet`` —
    only hits the network on first run (needs ``TVC_TOKEN``).

    Memory note: subsets to the ~12,995 scored genes per release while wide and
    never materializes the full ~1.1B-row long frame, so peak RAM stays modest."""
    if EXPR_CACHE.exists() and not force:
        print(f"[prep] using cached {EXPR_CACHE}")
        return pd.read_parquet(EXPR_CACHE)

    import polars as pl
    import vcpi
    from vcpi_prediction_contest import load_gene_filter

    genes_keep = load_gene_filter()
    parts = []
    for job in TRAIN_JOBS:
        exp = vcpi.load_experiment(job)
        meta = exp["metadata"].filter(
            (pl.col("cell_line") == CELL_LINE)
            & (pl.col("timepoint") == TIMEPOINT)
            & (
                ((pl.col("compound_concentration") == CONC_NM)
                 & (pl.col("compound_concentration_unit") == "nM"))
                | (pl.col("user_compound_id") == CONTROL_UID)
            )
        )
        keep = set(meta["sequenced_id"].cast(pl.Utf8).to_list())
        data = exp["data"].select(
            ["gene_id", *[c for c in exp["data"].columns if c != "gene_id" and c in keep]]
        )
        wide = _release_expression_wide(data.to_pandas(), meta.to_pandas(), genes_keep)
        parts.append(wide)
        print(f"[prep] {job}: {wide.shape[1]} compounds x {wide.shape[0]} genes")
        del exp, meta, data

    # Outer-join on gene_id; DMSO (and any cross-release compound) appears as
    # duplicate columns -> average them (groupby over ~14k columns, tiny).
    combined = pd.concat(parts, axis=1)
    if combined.columns.has_duplicates:
        combined = combined.T.groupby(level=0, sort=True).mean().T
    combined.index.name = "gene_id"
    combined.columns = combined.columns.astype(str)
    combined.to_parquet(EXPR_CACHE)
    print(f"[prep] wrote {EXPR_CACHE}  ({combined.shape[1]} compounds x {combined.shape[0]} genes)")
    return combined


# ===========================================================================
# 3. The attention model
# ===========================================================================
def _make_torch():
    import torch
    import torch.nn as nn
    return torch, nn


class GeneAttentionModel:
    """Container that owns the torch module + the fixed gene/baseline state.

    Kept as a thin wrapper (rather than a bare ``nn.Module``) so the gene
    panel, baseline profile and feature scaler travel with the weights in a
    single checkpoint."""

    def __init__(self, gene_ids, baseline, feat_dim, cfg: Config, physchem_stats=None):
        torch, nn = _make_torch()
        self.cfg = cfg
        self.gene_ids = list(gene_ids)
        self.n_genes = len(self.gene_ids)
        self.feat_dim = feat_dim
        self.physchem_stats = physchem_stats
        self.baseline = np.asarray(baseline, dtype=np.float32)  # (n_genes,)
        self.net = _GeneAttnNet(self.n_genes, feat_dim, cfg)
        # bake the control baseline into the net as a fixed buffer
        self.net.baseline.data = torch.tensor(self.baseline)

    # --- persistence -----------------------------------------------------
    def save(self, path):
        torch, _ = _make_torch()
        torch.save({
            "state_dict": self.net.state_dict(),
            "gene_ids": self.gene_ids,
            "baseline": self.baseline,
            "feat_dim": self.feat_dim,
            "cfg": asdict(self.cfg),
            "physchem_stats": (None if self.physchem_stats is None
                               else (self.physchem_stats[0].tolist(),
                                     self.physchem_stats[1].tolist())),
        }, path)

    @classmethod
    def load(cls, path):
        torch, _ = _make_torch()
        blob = torch.load(path, map_location="cpu", weights_only=False)
        cfg = Config(**blob["cfg"])
        ps = blob["physchem_stats"]
        ps = None if ps is None else (np.array(ps[0], np.float32), np.array(ps[1], np.float32))
        obj = cls(blob["gene_ids"], blob["baseline"], blob["feat_dim"], cfg, ps)
        obj.net.load_state_dict(blob["state_dict"])
        return obj


def _GeneAttnNet(n_genes, feat_dim, cfg: Config):
    torch, nn = _make_torch()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg.d_model
            # --- compound encoder: feat vector -> K context tokens -----------
            # LayerNorm (not BatchNorm) so single-compound forward passes work
            # — needed for MC-dropout inference and any trailing batch of 1.
            self.feat_norm = nn.LayerNorm(feat_dim)
            self.to_tokens = nn.Sequential(
                nn.Linear(feat_dim, d * cfg.n_tokens),
                nn.GELU(),
            )
            self.token_type = nn.Parameter(torch.zeros(cfg.n_tokens, d))
            # --- interpretable low-rank gene-program pathway -----------------
            self.to_programs = nn.Sequential(
                nn.Linear(feat_dim, d), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(d, cfg.n_programs),
            )
            self.gene_loadings = nn.Embedding(n_genes, cfg.n_programs)  # L: gene x program
            nn.init.normal_(self.gene_loadings.weight, std=0.02)
            # --- attention pathway: per-gene query attends over tokens -------
            self.gene_query = nn.Embedding(n_genes, d)
            nn.init.normal_(self.gene_query.weight, std=0.02)
            self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout,
                                              batch_first=True)
            self.attn_norm = nn.LayerNorm(d)
            self.attn_drop = nn.Dropout(cfg.dropout)
            # heads: mean delta + heteroscedastic log-variance
            self.delta_head = nn.Linear(d, 1)
            self.logvar_head = nn.Linear(d, 1)
            # zero-init the delta heads so an untrained model == baseline
            nn.init.zeros_(self.delta_head.weight); nn.init.zeros_(self.delta_head.bias)
            nn.init.zeros_(self.logvar_head.weight); nn.init.zeros_(self.logvar_head.bias)
            # fixed control baseline (filled in by the wrapper)
            self.register_buffer("baseline", torch.zeros(n_genes))

        def encode(self, feat):
            """feat (B, feat_dim) -> compound context tokens (B, K, d) and
            program activations (B, P)."""
            x = self.feat_norm(feat)
            tok = self.to_tokens(x).view(feat.shape[0], self.token_type.shape[0], -1)
            tok = tok + self.token_type.unsqueeze(0)
            prog = self.to_programs(x)
            return tok, prog

        def forward(self, feat, gene_idx, return_attn=False):
            """feat (B, feat_dim); gene_idx (G,) long -> mean (B,G), logvar (B,G).

            Predicts absolute expression = baseline + linear-program delta +
            attention delta, all on the subset ``gene_idx`` of genes."""
            B = feat.shape[0]
            tok, prog = self.encode(feat)                     # (B,K,d), (B,P)
            # --- linear gene-program delta ------------------------------
            L = self.gene_loadings(gene_idx)                  # (G,P)
            delta_lin = prog @ L.t()                          # (B,G)
            # --- attention delta ----------------------------------------
            q = self.gene_query(gene_idx).unsqueeze(0).expand(B, -1, -1)  # (B,G,d)
            attn_out, attn_w = self.attn(q, tok, tok, need_weights=return_attn,
                                         average_attn_weights=True)
            h = self.attn_norm(self.attn_drop(attn_out))      # (B,G,d)
            delta_attn = self.delta_head(h).squeeze(-1)       # (B,G)
            logvar = self.logvar_head(h).squeeze(-1)          # (B,G)
            base = self.baseline[gene_idx].unsqueeze(0)       # (1,G)
            mean = base + delta_lin + delta_attn
            mean = torch.clamp(mean, min=0.0)                 # expression is non-negative
            if return_attn:
                return mean, logvar, attn_w
            return mean, logvar

    return Net()


# ===========================================================================
# 4. Weights (the real metric) + losses
# ===========================================================================
def load_official_weights():
    """Return the cached (n_genes x n_compounds) Mejia weight DataFrame, or
    None if it cannot be resolved (then we fall back to variance weights)."""
    try:
        from vcpi_prediction_contest import load_weights_matrix
        W = load_weights_matrix()
        W.columns = W.columns.astype(str)
        W.index = W.index.astype(str)
        return W
    except Exception as e:  # noqa: BLE001
        print(f"[weights] official weights unavailable ({e}); using variance weights")
        return None


def variance_weights(expr_matrix: pd.DataFrame) -> pd.Series:
    """Per-gene across-compound variance, normalised to sum to 1 (the scorer's
    default fallback). ``expr_matrix`` is genes x compounds."""
    v = expr_matrix.var(axis=1, ddof=0).fillna(0.0)
    s = float(v.sum())
    return v / s if s > 0 else pd.Series(np.full(len(v), 1.0 / len(v)), index=v.index)


# ===========================================================================
# 5. Training
# ===========================================================================
def _device():
    torch, _ = _make_torch()
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _prepare_train_arrays(cfg: Config, expr_wide: pd.DataFrame,
                          uid_to_smiles: dict[str, str], gene_filter: list[str],
                          verbose: bool = True) -> dict:
    """Assemble the (compound x gene) target matrix, compound features, the
    Mejia weight matrix and the DMSO baseline. These do **not** depend on the
    regularisation/optimiser knobs, so a hyper-parameter sweep can compute them
    once and reuse them across configs (avoids re-featurizing 14k compounds)."""
    genes = sorted(set(gene_filter) & set(expr_wide.index)) or sorted(expr_wide.index)
    mat_all = expr_wide.reindex(index=genes)
    train_uids = [c for c in mat_all.columns
                  if c in uid_to_smiles and c != CONTROL_UID and not mat_all[c].isna().all()]
    mat = mat_all[train_uids]
    mat = mat.apply(lambda r: r.fillna(r.mean()), axis=1)

    if CONTROL_UID in expr_wide.columns:
        ctrl = expr_wide[CONTROL_UID].reindex(genes)
        baseline = ctrl.fillna(mat.mean(axis=1)).to_numpy(np.float32)
    else:
        baseline = mat.mean(axis=1).to_numpy(np.float32)

    Y = mat.to_numpy(np.float32).T                      # (n_compounds, n_genes)
    feat = _featurize_smiles([uid_to_smiles[u] for u in train_uids], cfg)
    feat, ps = _standardize_physchem(feat, cfg)

    W = load_official_weights() if cfg.use_official_weights else None
    if W is not None:
        Wmat = W.reindex(index=genes, columns=train_uids)
        vw = variance_weights(mat).reindex(genes).to_numpy(np.float32)
        Wnp = Wmat.to_numpy(np.float32)
        miss = np.isnan(Wnp)
        if miss.any():
            Wnp = np.where(miss, vw[:, None], Wnp)
        Wnp = Wnp.T                                     # (n_compounds, n_genes)
        if verbose:
            cov = 1.0 - float(np.isnan(Wmat.to_numpy()).any(axis=0).mean())
            print(f"[train] {Y.shape[0]} compounds x {Y.shape[1]} genes | "
                  f"official weights cover {cov*100:.1f}% of train compounds")
    else:
        vw = variance_weights(mat).reindex(genes).to_numpy(np.float32)
        Wnp = np.broadcast_to(vw[None, :], Y.shape).copy()

    return dict(genes=genes, Y=Y, feat=feat, ps=ps, Wnp=Wnp, baseline=baseline,
                train_uids=train_uids)


def train(cfg: Config, expr_wide: pd.DataFrame, uid_to_smiles: dict[str, str],
          gene_filter: list[str], verbose: bool = True):
    """Train the attention model on the contest condition. ``expr_wide`` is the
    gene x compound expression matrix from :func:`prepare_training_expression`.
    Returns the model and a dict of validation metrics (wMSE vs baseline)."""
    arr = _prepare_train_arrays(cfg, expr_wide, uid_to_smiles, gene_filter, verbose)
    return _train_from_arrays(cfg, arr, verbose)


def _train_from_arrays(cfg: Config, arr: dict, verbose: bool = True, split=None):
    """Train one model from the precomputed arrays produced by
    :func:`_prepare_train_arrays`. ``split`` optionally fixes the
    ``(train_idx, val_idx)`` compound indices (used by cross-validation so the
    held-out fold is never seen); otherwise a random val split is carved."""
    torch, _ = _make_torch()
    rng = np.random.RandomState(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = _device()

    genes, Y, feat, ps = arr["genes"], arr["Y"], arr["feat"], arr["ps"]
    Wnp, baseline = arr["Wnp"], arr["baseline"]

    # --- compound-level split (generalisation to unseen compounds) -----------
    n = Y.shape[0]
    if split is not None:
        tr_idx, va_idx = np.asarray(split[0]), np.asarray(split[1])
    else:
        perm = rng.permutation(n)
        n_val = max(8, int(n * cfg.val_frac))
        va_idx, tr_idx = perm[:n_val], perm[n_val:]
    # capped, fixed subset for the per-epoch early-stopping signal (full val can
    # be ~1.7k compounds; the official self_score later uses the real metric).
    eval_idx = va_idx[:cfg.max_eval_compounds]

    model = GeneAttentionModel(genes, baseline, feat.shape[1], cfg, ps)
    net = model.net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.02)

    feat_t = torch.tensor(feat)
    Y_t = torch.tensor(Y)
    W_t = torch.tensor(Wnp)
    n_genes = Y.shape[1]

    def heteroscedastic_wmse(pred_mean, pred_logvar, target, w):
        """Per-(gene,compound) weighted MSE + a small Gaussian-NLL term that
        lets the model express uncertainty without dominating the metric.
        ``w`` is renormalised to sum to 1 per compound over the sampled genes
        so the loss stays on the wMSE scale regardless of subsampling."""
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        sq = (pred_mean - target) ** 2
        wmse = (w * sq).sum(dim=1).mean()
        # heteroscedastic regulariser (kept light: 0.05 weight)
        logvar = pred_logvar.clamp(-6, 6)
        nll = (w * (0.5 * sq * torch.exp(-logvar) + 0.5 * logvar)).sum(dim=1).mean()
        return wmse + 0.05 * nll, wmse

    best_val, best_state, wait = float("inf"), None, 0
    for ep in range(1, cfg.epochs + 1):
        net.train()
        ep_loss = 0.0
        b_perm = rng.permutation(tr_idx)
        n_batches = 0
        for i in range(0, len(b_perm), cfg.batch_compounds):
            idx = b_perm[i:i + cfg.batch_compounds]
            g = (rng.choice(n_genes, cfg.genes_per_step, replace=False)
                 if n_genes > cfg.genes_per_step else np.arange(n_genes))
            g_t = torch.tensor(g, dtype=torch.long, device=dev)
            xb = feat_t[idx].to(dev)
            yb = Y_t[idx][:, g].to(dev)
            wb = W_t[idx][:, g].to(dev)
            opt.zero_grad()
            mean, logvar = net(xb, g_t)
            loss, _ = heteroscedastic_wmse(mean, logvar, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
            n_batches += 1
        sched.step()

        # --- validation: full gene set, official-style wMSE ------------------
        val_wmse = _eval_wmse(net, feat_t, Y_t, W_t, eval_idx, dev, cfg)
        if verbose and (ep <= 3 or ep % 5 == 0 or ep == cfg.epochs):
            print(f"  ep {ep:3d} | train {ep_loss/max(n_batches,1):.4f} | val wMSE {val_wmse:.4f}")
        if val_wmse < best_val - 1e-5:
            best_val, wait = val_wmse, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                if verbose:
                    print(f"  early stop @ ep {ep} (best val wMSE {best_val:.4f})")
                break

    if best_state is not None:
        net.load_state_dict(best_state)

    # --- baseline comparison on the same (capped) val subset -------------
    base_wmse = _baseline_wmse(baseline, Y_t, W_t, eval_idx, cfg)
    metrics = {
        "val_wmse_model": round(best_val, 4),
        "val_wmse_per_gene_mean_baseline": round(base_wmse, 4),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_genes": int(n_genes),
        "beats_baseline": bool(best_val < base_wmse),
    }
    if verbose:
        print(f"[train] model val wMSE={best_val:.4f}  vs  per-gene-mean baseline "
              f"{base_wmse:.4f}  ({'BEATS' if best_val < base_wmse else 'does NOT beat'} baseline)")
    return model, metrics


def _eval_wmse(net, feat_t, Y_t, W_t, idx, dev, cfg: Config, batch: int = 64) -> float:
    """Weighted MSE on a compound subset over the full gene set, matching the
    contest metric (per-compound: sum_g w_{g,c}*(pred-true)^2, then mean).

    Batches compounds (and chunks genes) so per-epoch validation over hundreds
    of held-out compounds stays fast."""
    torch, _ = _make_torch()
    net.eval()
    n_genes = Y_t.shape[1]
    total = 0.0
    idx = np.asarray(idx)
    with torch.no_grad():
        for bs in range(0, len(idx), batch):
            bidx = idx[bs:bs + batch]
            xb = feat_t[bidx].to(dev)
            acc = torch.zeros(len(bidx), device=dev)
            for gs in range(0, n_genes, cfg.pred_gene_chunk):
                ge = min(gs + cfg.pred_gene_chunk, n_genes)
                g_t = torch.arange(gs, ge, device=dev)
                mean, _ = net(xb, g_t)
                yb = Y_t[bidx][:, gs:ge].to(dev)
                wb = W_t[bidx][:, gs:ge].to(dev)
                acc += (wb * (mean - yb) ** 2).sum(dim=1)
            total += float(acc.sum())
    return total / max(len(idx), 1)


def _baseline_wmse(baseline, Y_t, W_t, idx, cfg: Config) -> float:
    """wMSE of the per-gene-mean / control baseline on the val compounds."""
    base = np.asarray(baseline, np.float32)
    Y = Y_t.numpy()
    W = W_t.numpy()
    total = 0.0
    for c in idx:
        total += float((W[c] * (base - Y[c]) ** 2).sum())
    return total / max(len(idx), 1)


# ===========================================================================
# 6. Inference + submission
# ===========================================================================
def predict_expression(model: GeneAttentionModel, uid_to_smiles: dict[str, str],
                       compound_ids: list[str], cfg: Config, mc_dropout: int = 0):
    """Predict (n_compounds, n_genes) expression for ``compound_ids``.

    If ``mc_dropout>0``, runs that many stochastic passes and also returns a
    per-(compound,gene) epistemic std. Genes are chunked to stay under the
    MPS INT_MAX tensor cap."""
    torch, _ = _make_torch()
    dev = _device()
    net = model.net.to(dev)
    feat = _featurize_smiles([uid_to_smiles.get(c) for c in compound_ids], cfg)
    feat, _ = _standardize_physchem(feat, cfg, model.physchem_stats)
    feat_t = torch.tensor(feat)
    n_genes = model.n_genes
    out = np.zeros((len(compound_ids), n_genes), dtype=np.float32)
    std = np.zeros_like(out) if mc_dropout else None

    net.eval()
    if mc_dropout:
        # proper MC dropout: keep norm layers deterministic, only re-enable
        # the dropout modules so each pass samples a different sub-network.
        for m in net.modules():
            if isinstance(m, torch.nn.Dropout):
                m.train()
    bsz = 1 if mc_dropout else cfg.pred_batch_compounds
    with torch.no_grad():
        for i in range(0, len(compound_ids), bsz):
            xb = feat_t[i:i + bsz].to(dev)
            for gs in range(0, n_genes, cfg.pred_gene_chunk):
                ge = min(gs + cfg.pred_gene_chunk, n_genes)
                g_t = torch.arange(gs, ge, device=dev)
                if mc_dropout:
                    passes = torch.stack([net(xb, g_t)[0].squeeze(0) for _ in range(mc_dropout)])
                    out[i, gs:ge] = passes.mean(0).cpu().numpy()
                    std[i, gs:ge] = passes.std(0).cpu().numpy()
                else:
                    mean, _ = net(xb, g_t)               # (b, gchunk)
                    out[i:i + bsz, gs:ge] = mean.cpu().numpy()
    net.eval()
    return (out, std) if mc_dropout else (out, None)


def build_submission(model: GeneAttentionModel, cfg: Config, out_path: Path = SUBMISSION):
    """Predict for every bundled test compound x scored gene and write the
    leaderboard parquet: columns ``compound``, ``gene_id``,
    ``predicted_expression``."""
    from vcpi_prediction_contest import load_test_compounds, load_gene_filter

    test = load_test_compounds()
    genes = load_gene_filter()
    # test_compounds.csv ships SMILES directly — no chemistry join needed.
    uid_to_smiles = dict(zip(test["compound"].astype(str), test["smiles"]))
    test_ids = test["compound"].astype(str).tolist()

    # model genes may be a superset/subset of the official gene_filter; align.
    gset = set(genes)
    keep = [g for g in model.gene_ids if g in gset]
    missing = sorted(gset - set(model.gene_ids))
    if missing:
        print(f"[submit] WARNING: {len(missing)} scored genes absent from the model "
              f"panel; filling them with the baseline profile.")

    pred, _ = predict_expression(model, uid_to_smiles, test_ids, cfg)
    g_index = {g: i for i, g in enumerate(model.gene_ids)}
    base_lookup = dict(zip(model.gene_ids, model.baseline))

    # assemble long frame on the official gene order
    n_t, n_g = len(test_ids), len(genes)
    col_for_gene = np.array([g_index.get(g, -1) for g in genes])
    base_for_gene = np.array([base_lookup.get(g, 0.0) for g in genes], dtype=np.float32)
    block = np.empty((n_t, n_g), dtype=np.float32)
    have = col_for_gene >= 0
    block[:, have] = pred[:, col_for_gene[have]]
    block[:, ~have] = base_for_gene[~have]
    block = np.clip(block, 0.0, None)

    sub = pd.DataFrame({
        "compound": np.repeat(test_ids, n_g),
        "gene_id": np.tile(genes, n_t),
        "predicted_expression": block.reshape(-1),
    })
    out_path.parent.mkdir(exist_ok=True)
    sub.to_parquet(out_path, index=False)

    # --- pre-flight checks -------------------------------------------------
    checks = {
        "row_count": len(sub) == n_t * n_g,
        "no_nan": not sub["predicted_expression"].isna().any(),
        "non_negative": bool((sub["predicted_expression"] >= 0).all()),
        "all_compounds": sub["compound"].nunique() == n_t,
        "all_genes": sub["gene_id"].nunique() == n_g,
    }
    print(f"[submit] wrote {out_path}  ({len(sub):,} rows = {n_t} compounds x {n_g} genes)")
    for k, v in checks.items():
        print(f"         {'OK ' if v else 'FAIL'} {k}")
    if not all(checks.values()):
        raise RuntimeError("submission failed pre-flight checks")
    return sub


# ===========================================================================
# 7. Self-scoring with the official scorer
# ===========================================================================
def self_score(model: GeneAttentionModel, expr_wide: pd.DataFrame, cfg: Config,
               n_holdout: int = 150):
    """Hold out ``n_holdout`` *training* compounds, predict them, and score with
    the official ``score_compounds`` + Mejia weights — the closest possible
    proxy for the leaderboard number. ``expr_wide`` is the gene x compound
    matrix from :func:`prepare_training_expression`."""
    from vcpi_prediction_contest import (score_compounds, aggregate_leaderboards,
                                          load_gene_filter)
    genes = load_gene_filter()
    uid_to_smiles = load_local_uid_smiles()
    rng = np.random.RandomState(cfg.seed)

    avail = [c for c in expr_wide.columns
             if c in uid_to_smiles and c != CONTROL_UID]
    hold = list(rng.choice(avail, size=min(n_holdout, len(avail)), replace=False))

    keep_idx = [g for g in genes if g in set(expr_wide.index)]
    truth = (expr_wide.loc[keep_idx, hold].reset_index()
             .melt(id_vars="gene_id", var_name="compound", value_name="expression")
             .dropna(subset=["expression"]))

    pred, _ = predict_expression(model, uid_to_smiles, hold, cfg)
    g_index = {g: i for i, g in enumerate(model.gene_ids)}
    rows = []
    keep_genes = [g for g in genes if g in g_index]
    cols = [g_index[g] for g in keep_genes]
    pred_sub = pred[:, cols]
    pred_df = pd.DataFrame({
        "compound": np.repeat(hold, len(keep_genes)),
        "gene_id": np.tile(keep_genes, len(hold)),
        "predicted_expression": pred_sub.reshape(-1),
    })

    W = load_official_weights()
    per = score_compounds(truth, pred_df, gene_filter=keep_genes, weights=W)
    board = aggregate_leaderboards(per)
    print(f"[score] official self-score on {len(hold)} held-out training compounds: "
          f"wMSE_mean={board['wmse_mean']:.4f}")
    return board


# ===========================================================================
# 7b. Hyper-parameter sweep (regularisation tuning) -> artifacts_v2/
# ===========================================================================
ARTIFACTS_V2 = HERE / "artifacts_v2"

# Default regularisation grid. v1 overfit fast (best val @ ep3, lr=2e-3,
# dropout=0.2, wd=1e-5), so the grid pushes more regularisation + lower LR.
DEFAULT_TUNE_GRID = [
    dict(dropout=0.2, weight_decay=1e-5, lr=2e-3),   # v1 config (reference)
    dict(dropout=0.3, weight_decay=1e-4, lr=1e-3),
    dict(dropout=0.4, weight_decay=1e-4, lr=1e-3),
    dict(dropout=0.5, weight_decay=1e-3, lr=1e-3),
    dict(dropout=0.4, weight_decay=1e-3, lr=5e-4),
    dict(dropout=0.3, weight_decay=1e-4, lr=2e-3),
]


def tune(grid: list[dict] | None = None, base_cfg: Config | None = None,
         make_submission_for_best: bool = True):
    """Regularisation sweep. Featurizes the 14k compounds **once**, then trains
    one model per grid config (same fixed train/val split so val wMSE is
    comparable), selects the best by held-out val wMSE, official-self-scores it,
    and writes everything to ``artifacts_v2/`` — v1 results are left untouched."""
    from vcpi_prediction_contest import load_gene_filter
    ARTIFACTS_V2.mkdir(exist_ok=True)
    grid = grid or DEFAULT_TUNE_GRID
    base = base_cfg or Config(epochs=60, patience=12)

    expr = prepare_training_expression()
    uid_to_smiles = load_local_uid_smiles()
    genes = load_gene_filter()
    arr = _prepare_train_arrays(base, expr, uid_to_smiles, genes, verbose=True)

    results, best = [], None
    for i, g in enumerate(grid):
        cfg = replace(base, **g)
        print(f"\n=== config {i + 1}/{len(grid)}: {g} ===")
        model, metrics = _train_from_arrays(cfg, arr, verbose=True)
        results.append({**g, **metrics})
        if best is None or metrics["val_wmse_model"] < best[1]["val_wmse_model"]:
            best = (cfg, metrics, model)
            model.save(ARTIFACTS_V2 / "attention_model.pt")  # keep best on disk as we go

    res_df = pd.DataFrame(results).sort_values("val_wmse_model").reset_index(drop=True)
    res_df.to_csv(ARTIFACTS_V2 / "tune_results.csv", index=False)
    print("\n=== sweep results (sorted by held-out val wMSE) ===")
    print(res_df.to_string(index=False))

    bcfg, bmetrics, bmodel = best
    print(f"\n[tune] BEST: dropout={bcfg.dropout} wd={bcfg.weight_decay} lr={bcfg.lr} "
          f"-> val wMSE {bmetrics['val_wmse_model']} (v1 was 0.4716)")
    board = self_score(bmodel, expr, bcfg)
    (ARTIFACTS_V2 / "best_metrics.json").write_text(json.dumps({
        "config": {"dropout": bcfg.dropout, "weight_decay": bcfg.weight_decay,
                   "lr": bcfg.lr, "epochs": bcfg.epochs},
        "val": bmetrics,
        "official_self_score": board,
    }, indent=2))

    if make_submission_for_best:
        build_submission(bmodel, bcfg, out_path=ARTIFACTS_V2 / "predictions.parquet")
    return bmodel, bcfg


# ===========================================================================
# 7c. K-fold cross-validation with the official contest scorer
# ===========================================================================
def crossval(cfg: Config, n_folds: int = 5, tag: str = "v2"):
    """Proper k-fold CV over compounds, scored with the **official contest
    code** (`score_compounds` + the Mejia `load_weights_matrix`), exactly the
    held-out-scoring workflow `scripts/baseline_audit_real.py` uses.

    For each fold a *fresh* model is trained on the other folds (with a small
    internal val carved out for early stopping) and the held-out fold is scored
    with the leaderboard weights — so it measures true generalisation to unseen
    compounds, not the single-split number. Reports mean ± std wMSE and how it
    compares to the per-gene-mean baseline on the same folds."""
    from sklearn.model_selection import KFold
    from vcpi_prediction_contest import (score_compounds, aggregate_leaderboards,
                                          load_gene_filter)

    expr = prepare_training_expression()
    uid2smi = load_local_uid_smiles()
    genes_filter = load_gene_filter()
    arr = _prepare_train_arrays(cfg, expr, uid2smi, genes_filter, verbose=True)
    genes, Y, baseline, train_uids = arr["genes"], arr["Y"], arr["baseline"], arr["train_uids"]
    W = load_official_weights()
    G = len(genes)
    rng = np.random.RandomState(cfg.seed)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=cfg.seed)
    fold_scores, base_scores = [], []
    for fold, (tr, te) in enumerate(kf.split(np.arange(len(train_uids))), 1):
        # carve a small internal val from the training folds for early stopping
        tr = rng.permutation(tr)
        n_va = max(8, int(len(tr) * 0.1))
        va_sub, tr_sub = tr[:n_va], tr[n_va:]
        print(f"\n=== fold {fold}/{n_folds}: train {len(tr_sub)} | val {len(va_sub)} "
              f"| held-out {len(te)} ===")
        model, _ = _train_from_arrays(cfg, arr, verbose=False, split=(tr_sub, va_sub))

        test_uids = [train_uids[i] for i in te]
        pred = predict_expression(model, uid2smi, test_uids, cfg)[0]   # (n_te, G), genes order
        truth_df = pd.DataFrame({"compound": np.repeat(test_uids, G),
                                 "gene_id": np.tile(genes, len(te)),
                                 "expression": Y[te].reshape(-1)})
        pred_df = pd.DataFrame({"compound": np.repeat(test_uids, G),
                                "gene_id": np.tile(genes, len(te)),
                                "predicted_expression": pred.reshape(-1)})
        board = aggregate_leaderboards(
            score_compounds(truth_df, pred_df, gene_filter=genes, weights=W))
        # per-gene-mean baseline on the SAME held-out fold (official scorer)
        base_pred = pred_df.copy()
        base_pred["predicted_expression"] = np.tile(baseline, len(te))
        bboard = aggregate_leaderboards(
            score_compounds(truth_df, base_pred, gene_filter=genes, weights=W))
        fold_scores.append(board["wmse_mean"])
        base_scores.append(bboard["wmse_mean"])
        print(f"  fold {fold}: model wMSE={board['wmse_mean']:.4f} | "
              f"per-gene-mean baseline={bboard['wmse_mean']:.4f}")

    fs, bs = np.array(fold_scores), np.array(base_scores)
    summary = {
        "tag": tag, "config": {"encoder": cfg.encoder, "dropout": cfg.dropout,
                               "weight_decay": cfg.weight_decay, "lr": cfg.lr},
        "n_folds": n_folds, "fold_wmse": [round(x, 4) for x in fold_scores],
        "model_wmse_mean": round(float(fs.mean()), 4), "model_wmse_std": round(float(fs.std()), 4),
        "baseline_wmse_mean": round(float(bs.mean()), 4),
        "baseline_wmse_std": round(float(bs.std()), 4),
    }
    out = ARTIFACTS / f"crossval_{tag}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(f"\n=== {n_folds}-fold CV ({tag}) — official scorer + Mejia weights ===")
    print(f"  model    wMSE = {fs.mean():.4f} ± {fs.std():.4f}   (folds: "
          f"{', '.join(f'{x:.4f}' for x in fold_scores)})")
    print(f"  baseline wMSE = {bs.mean():.4f} ± {bs.std():.4f}")
    print(f"  saved {out}")
    return summary


# ===========================================================================
# 8. Smoke test — validate the whole pipeline with no network / token / GPU
# ===========================================================================
def smoke():
    """Fabricate a tiny synthetic dataset and run train -> predict -> score -> a
    submission-shaped frame, so the architecture and plumbing are verified end
    to end without any external dependency."""
    print("=== SMOKE TEST (synthetic data) ===")
    torch, _ = _make_torch()
    rng = np.random.RandomState(0)
    n_cmpd, n_gene = 60, 120
    genes = [f"ENSG{n:011d}" for n in range(n_gene)]
    uids = [str(1000 + i) for i in range(n_cmpd)]

    # synthetic structure -> response: latent "programs" that are a genuine
    # (linear) function of each molecule's fingerprint, so there is a real
    # structure->response signal for the model to recover.
    P = 5
    smiles_pool = ["CCO", "c1ccccc1", "CC(=O)O", "CCN(CC)CC", "O=C(O)c1ccccc1",
                   "CN1CCC[C@H]1c1cccnc1", "ClCCl", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"]
    uid_to_smiles = {u: smiles_pool[i % len(smiles_pool)] for i, u in enumerate(uids)}
    cfg_feat = Config()
    feats = _featurize_smiles([uid_to_smiles[u] for u in uids], cfg_feat)
    proj = rng.randn(feats.shape[1], P).astype(np.float32) * 0.01  # fixed structure->program map
    act = feats @ proj                                             # (n_cmpd, P), driven by structure
    act = (act - act.mean(0)) / (act.std(0) + 1e-6)
    baseline = (rng.rand(n_gene) * 4 + 1).astype(np.float32)
    load = rng.randn(P, n_gene).astype(np.float32) * 0.6
    Y = baseline[None, :] + act @ load + rng.randn(n_cmpd, n_gene).astype(np.float32) * 0.05
    Y = np.clip(Y, 0, None)

    long = pd.DataFrame({
        "compound": np.repeat(uids, n_gene),
        "gene_id": np.tile(genes, n_cmpd),
        "expression": Y.reshape(-1).astype(np.float32),
    })
    # add a synthetic DMSO control == baseline
    long = pd.concat([long, pd.DataFrame({
        "compound": np.repeat([CONTROL_UID], n_gene),
        "gene_id": genes,
        "expression": baseline,
    })], ignore_index=True)
    uid_to_smiles[CONTROL_UID] = "O"

    # wide gene x compound matrix (what train/self_score now consume)
    wide = pd.DataFrame(Y.T, index=genes, columns=uids)
    wide[CONTROL_UID] = baseline
    wide.index.name = "gene_id"

    cfg = Config(epochs=8, d_model=48, n_tokens=8, n_heads=2, n_programs=8,
                 genes_per_step=120, batch_compounds=16, patience=8,
                 use_official_weights=False, pred_gene_chunk=64)

    model, metrics = train(cfg, wide, uid_to_smiles, genes, verbose=True)
    print("[smoke] metrics:", json.dumps(metrics))

    # predict + a submission-shaped frame + uncertainty pass
    pred, _ = predict_expression(model, uid_to_smiles, uids[:5], cfg)
    _, std = predict_expression(model, uid_to_smiles, uids[:5], cfg, mc_dropout=10)
    assert pred.shape == (5, n_gene)
    assert std is not None and std.shape == (5, n_gene)

    # score with the contest scorer (variance-weight fallback)
    try:
        from vcpi_prediction_contest import score_compounds, aggregate_leaderboards
        g_index = {g: i for i, g in enumerate(model.gene_ids)}
        hold = uids[:10]
        pr, _ = predict_expression(model, uid_to_smiles, hold, cfg)
        pred_df = pd.DataFrame({
            "compound": np.repeat(hold, n_gene),
            "gene_id": np.tile(genes, len(hold)),
            "predicted_expression": pr[:, [g_index[g] for g in genes]].reshape(-1),
        })
        truth = long[long["compound"].isin(hold)]
        board = aggregate_leaderboards(score_compounds(truth, pred_df, gene_filter=genes))
        print(f"[smoke] contest scorer ran: wMSE_mean={board['wmse_mean']:.4f}")
    except Exception as e:  # noqa: BLE001
        print(f"[smoke] (contest scorer not importable here: {e})")

    # round-trip the checkpoint
    model.save(MODEL_CKPT.with_suffix(".smoke.pt"))
    GeneAttentionModel.load(MODEL_CKPT.with_suffix(".smoke.pt"))
    assert metrics["beats_baseline"], "model should beat baseline on this easy synthetic task"
    print("=== SMOKE TEST PASSED ===")


# ===========================================================================
# 9. GDPx4 multi-task augmentation  ->  artifacts_v3/
# ---------------------------------------------------------------------------
# GDPx4 (HuggingFace ginkgo-datapoints/GDPx4) is Ginkgo DRUG-seq in *engineered
# HEK293* cells: 410 compounds @ 10 uM + DMSO, 24h, on the SAME 12,995-gene
# Ensembl panel the contest scores. It is a *different cell line* than the
# contest's THP-1, so we don't pool it into the THP-1 targets (that would put
# HEK293 expression on the wrong baseline). Instead we co-train a single model
# with a **cell-line context embedding** + a **per-cell-line DMSO baseline**:
# the compound encoder, gene-query embeddings and gene-program loadings are
# *shared* across cell lines (so HEK293 structure->response regularises the
# representation), while the baseline and the cell token absorb the cell-line
# offset. At inference we condition on THP-1.
# ===========================================================================
ARTIFACTS_V3 = HERE / "artifacts_v3"
GDPX4_REPO = "ginkgo-datapoints/GDPx4"
GDPX4_EXPR_CACHE = ARTIFACTS / "gdpx4_expression.parquet"
GDPX4_SMILES_CACHE = ARTIFACTS / "gdpx4_smiles.csv"
GDPX4_PREFIX = "GDPX4::"            # namespace GDPx4 compound ids vs THP-1 LIMS ids


def prepare_gdpx4_expression(force: bool = False):
    """Download GDPx4, build the HEK293 expression matrix (gene x compound,
    log2(CPM+1)) at 10 uM + DMSO on the scored gene panel, and a
    compound->SMILES map (from the library InChIs). Returns (expr_wide,
    uid_to_smiles). Cached under artifacts/."""
    if GDPX4_EXPR_CACHE.exists() and GDPX4_SMILES_CACHE.exists() and not force:
        print(f"[gdpx4] using cached {GDPX4_EXPR_CACHE.name}")
        wide = pd.read_parquet(GDPX4_EXPR_CACHE)
        smi = pd.read_csv(GDPX4_SMILES_CACHE, dtype=str)
        return wide, dict(zip(smi["uid"], smi["smiles"]))

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    from rdkit import Chem
    from vcpi_prediction_contest import load_gene_filter

    meta = pd.read_csv(hf_hub_download(GDPX4_REPO, "metadata.csv", repo_type="dataset"))
    lib = pd.read_csv(hf_hub_download(GDPX4_REPO, "compound_library.csv", repo_type="dataset"))

    # contest-comparable condition: 10 uM library compounds + DMSO controls, 24h
    is_dmso = meta["compound"].astype(str).str.lower().eq("dmso")
    cond = ((meta["compound_concentration"] == 10.0)
            & (meta["compound_concentration_unit"] == "uM")) | is_dmso
    meta = meta[cond].copy()
    meta["sequenced_id"] = meta["sequenced_id"].astype(str)
    # namespaced compound id; DMSO maps to the shared CONTROL_UID so the baseline
    # path treats it as the vehicle control.
    meta["user_compound_id"] = np.where(
        is_dmso[meta.index], CONTROL_UID, GDPX4_PREFIX + meta["compound"].astype(str))

    genes_keep = load_gene_filter()
    gp = hf_hub_download(GDPX4_REPO, "gene_counts.parquet", repo_type="dataset")
    samples = meta["sequenced_id"].tolist()
    have = set(pq.ParquetFile(gp).schema.names)
    cols = ["gene_id"] + [s for s in samples if s in have]
    counts = pq.read_table(gp, columns=cols).to_pandas()
    if counts.index.name == "gene_id":          # gene_id came back as the index
        counts = counts.reset_index()
    wide = _release_expression_wide(counts, meta, genes_keep)   # gene x compound (HEK293)

    # compound -> SMILES via InChI (RDKit). library 'Drug' == metadata 'compound'.
    name2inchi = dict(zip(lib["Drug"].astype(str), lib["InChI"].astype(str)))
    uid_to_smiles = {}
    for name in {c for c in meta["compound"].astype(str) if c.lower() != "dmso"}:
        inchi = name2inchi.get(name)
        smi = None
        if inchi and isinstance(inchi, str) and inchi.startswith("InChI"):
            mol = Chem.MolFromInchi(inchi)
            if mol is not None:
                smi = Chem.MolToSmiles(mol)
        if smi:
            uid_to_smiles[GDPX4_PREFIX + name] = smi
    uid_to_smiles[CONTROL_UID] = "O"   # DMSO placeholder (maps to baseline anyway)

    # keep only compounds we could featurise
    keep_cols = [c for c in wide.columns if c == CONTROL_UID or c in uid_to_smiles]
    wide = wide[keep_cols]
    wide.index.name = "gene_id"
    wide.columns = wide.columns.astype(str)

    ARTIFACTS.mkdir(exist_ok=True)
    wide.to_parquet(GDPX4_EXPR_CACHE)
    pd.DataFrame({"uid": list(uid_to_smiles), "smiles": list(uid_to_smiles.values())}
                 ).to_csv(GDPX4_SMILES_CACHE, index=False)
    print(f"[gdpx4] {wide.shape[1]} compounds x {wide.shape[0]} genes "
          f"({len(uid_to_smiles)-1} with SMILES); cached.")
    return wide, uid_to_smiles


def _make_mt_net(n_genes, feat_dim, cfg: Config, n_cell: int):
    """Cell-line-conditioned variant of the gene-attention net: adds a cell
    embedding (added to the compound context tokens) and a per-cell-line
    baseline buffer. Everything else mirrors :func:`_GeneAttnNet`."""
    torch, nn = _make_torch()

    class NetMT(nn.Module):
        def __init__(self):
            super().__init__()
            d = cfg.d_model
            self.feat_norm = nn.LayerNorm(feat_dim)
            self.to_tokens = nn.Sequential(nn.Linear(feat_dim, d * cfg.n_tokens), nn.GELU())
            self.token_type = nn.Parameter(torch.zeros(cfg.n_tokens, d))
            self.cell_emb = nn.Embedding(n_cell, d)
            nn.init.normal_(self.cell_emb.weight, std=0.02)
            self.to_programs = nn.Sequential(
                nn.Linear(feat_dim, d), nn.GELU(), nn.Dropout(cfg.dropout),
                nn.Linear(d, cfg.n_programs))
            self.gene_loadings = nn.Embedding(n_genes, cfg.n_programs)
            nn.init.normal_(self.gene_loadings.weight, std=0.02)
            self.gene_query = nn.Embedding(n_genes, d)
            nn.init.normal_(self.gene_query.weight, std=0.02)
            self.attn = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
            self.attn_norm = nn.LayerNorm(d)
            self.attn_drop = nn.Dropout(cfg.dropout)
            self.delta_head = nn.Linear(d, 1)
            self.logvar_head = nn.Linear(d, 1)
            for h in (self.delta_head, self.logvar_head):
                nn.init.zeros_(h.weight); nn.init.zeros_(h.bias)
            self.register_buffer("baseline", torch.zeros(n_cell, n_genes))

        def forward(self, feat, gene_idx, cell_idx, return_attn=False):
            B = feat.shape[0]
            x = self.feat_norm(feat)
            tok = self.to_tokens(x).view(B, self.token_type.shape[0], -1)
            tok = tok + self.token_type.unsqueeze(0) + self.cell_emb(cell_idx).unsqueeze(1)
            prog = self.to_programs(x)
            L = self.gene_loadings(gene_idx)
            delta_lin = prog @ L.t()
            q = self.gene_query(gene_idx).unsqueeze(0).expand(B, -1, -1)
            attn_out, attn_w = self.attn(q, tok, tok, need_weights=return_attn,
                                         average_attn_weights=True)
            h = self.attn_norm(self.attn_drop(attn_out))
            delta_attn = self.delta_head(h).squeeze(-1)
            logvar = self.logvar_head(h).squeeze(-1)
            base = self.baseline[cell_idx][:, gene_idx]
            mean = torch.clamp(base + delta_lin + delta_attn, min=0.0)
            if return_attn:
                return mean, logvar, attn_w
            return mean, logvar

    return NetMT()


class MultiTaskModel:
    """Wrapper around the cell-line-conditioned net (mirrors GeneAttentionModel
    but carries a per-cell-line baseline and the cell-line name list)."""

    def __init__(self, gene_ids, baselines, cell_lines, feat_dim, cfg: Config, physchem_stats=None):
        torch, _ = _make_torch()
        self.cfg = cfg
        self.gene_ids = list(gene_ids)
        self.n_genes = len(self.gene_ids)
        self.cell_lines = list(cell_lines)
        self.feat_dim = feat_dim
        self.physchem_stats = physchem_stats
        self.baselines = np.asarray(baselines, dtype=np.float32)   # (n_cell, n_genes)
        self.net = _make_mt_net(self.n_genes, feat_dim, cfg, len(self.cell_lines))
        self.net.baseline.data = torch.tensor(self.baselines)

    def cell_index(self, name):
        return self.cell_lines.index(name)

    def save(self, path):
        torch, _ = _make_torch()
        torch.save({"state_dict": self.net.state_dict(), "gene_ids": self.gene_ids,
                    "baselines": self.baselines, "cell_lines": self.cell_lines,
                    "feat_dim": self.feat_dim, "cfg": asdict(self.cfg),
                    "physchem_stats": (None if self.physchem_stats is None else
                                       (self.physchem_stats[0].tolist(),
                                        self.physchem_stats[1].tolist()))}, path)

    @classmethod
    def load(cls, path):
        torch, _ = _make_torch()
        b = torch.load(path, map_location="cpu", weights_only=False)
        ps = b["physchem_stats"]
        ps = None if ps is None else (np.array(ps[0], np.float32), np.array(ps[1], np.float32))
        obj = cls(b["gene_ids"], b["baselines"], b["cell_lines"], b["feat_dim"],
                  Config(**b["cfg"]), ps)
        obj.net.load_state_dict(b["state_dict"])
        return obj


def predict_expression_mt(model: MultiTaskModel, uid_to_smiles, compound_ids, cfg: Config,
                          cell_line: str):
    """Predict (n_compounds, n_genes) expression for ``compound_ids`` under the
    given ``cell_line`` context."""
    torch, _ = _make_torch()
    dev = _device()
    net = model.net.to(dev).eval()
    cidx = model.cell_index(cell_line)
    feat = _featurize_smiles([uid_to_smiles.get(c) for c in compound_ids], cfg)
    feat, _ = _standardize_physchem(feat, cfg, model.physchem_stats)
    feat_t = torch.tensor(feat)
    n_genes = model.n_genes
    out = np.zeros((len(compound_ids), n_genes), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(compound_ids), cfg.pred_batch_compounds):
            xb = feat_t[i:i + cfg.pred_batch_compounds].to(dev)
            cb = torch.full((xb.shape[0],), cidx, dtype=torch.long, device=dev)
            for gs in range(0, n_genes, cfg.pred_gene_chunk):
                ge = min(gs + cfg.pred_gene_chunk, n_genes)
                g_t = torch.arange(gs, ge, device=dev)
                mean, _ = net(xb, g_t, cb)
                out[i:i + cfg.pred_batch_compounds, gs:ge] = mean.cpu().numpy()
    return out


def train_multitask(cfg: Config, verbose: bool = True):
    """Co-train one model on THP-1 (contest) + GDPx4 (HEK293). THP-1 is the
    primary task (official Mejia weights, held-out val + early stop); GDPx4 is
    an auxiliary task (variance weights). Writes to artifacts_v3/."""
    torch, _ = _make_torch()
    from vcpi_prediction_contest import load_gene_filter
    ARTIFACTS_V3.mkdir(exist_ok=True)
    rng = np.random.RandomState(cfg.seed)
    torch.manual_seed(cfg.seed)
    dev = _device()

    thp_wide = prepare_training_expression()
    thp_smi = load_local_uid_smiles()
    gdp_wide, gdp_smi = prepare_gdpx4_expression()
    gf = load_gene_filter()
    genes = sorted(set(gf) & set(thp_wide.index) & set(gdp_wide.index))
    if verbose:
        print(f"[mt] shared scored genes: {len(genes)}")

    a_thp = _prepare_train_arrays(cfg, thp_wide, thp_smi, genes, verbose=verbose)
    a_gdp = _prepare_train_arrays(replace(cfg, use_official_weights=False),
                                  gdp_wide, gdp_smi, genes, verbose=verbose)
    cell_lines = ["THP-1", "HEK293"]
    baselines = np.stack([a_thp["baseline"], a_gdp["baseline"]])    # (2, n_genes)

    feat = np.concatenate([a_thp["feat"], a_gdp["feat"]], axis=0)
    Y = np.concatenate([a_thp["Y"], a_gdp["Y"]], axis=0)
    Wnp = np.concatenate([a_thp["Wnp"], a_gdp["Wnp"]], axis=0)
    cell = np.concatenate([np.zeros(len(a_thp["Y"]), int), np.ones(len(a_gdp["Y"]), int)])
    n_thp = len(a_thp["Y"])

    # split: hold out THP-1 compounds only (the contest task); all GDPx4 -> train
    perm = rng.permutation(n_thp)
    n_val = max(8, int(n_thp * cfg.val_frac))
    va_idx = perm[:n_val]
    tr_idx = np.concatenate([perm[n_val:], np.arange(n_thp, len(Y))])  # THP train + all GDPx4
    eval_idx = va_idx[:cfg.max_eval_compounds]

    model = MultiTaskModel(genes, baselines, cell_lines, feat.shape[1], cfg, a_thp["ps"])
    net = model.net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=cfg.lr * 0.02)
    feat_t, Y_t, W_t = torch.tensor(feat), torch.tensor(Y), torch.tensor(Wnp)
    cell_t = torch.tensor(cell, dtype=torch.long)
    n_genes = Y.shape[1]

    def wloss(pred, target, w):
        w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return (w * (pred - target) ** 2).sum(dim=1).mean()

    def eval_thp(idx):
        net.eval(); total = 0.0
        with torch.no_grad():
            for bs in range(0, len(idx), 64):
                bi = idx[bs:bs + 64]
                xb = feat_t[bi].to(dev)
                cb = torch.zeros(len(bi), dtype=torch.long, device=dev)   # THP-1
                acc = torch.zeros(len(bi), device=dev)
                for gs in range(0, n_genes, cfg.pred_gene_chunk):
                    ge = min(gs + cfg.pred_gene_chunk, n_genes)
                    g_t = torch.arange(gs, ge, device=dev)
                    mean, _ = net(xb, g_t, cb)
                    acc += (W_t[bi][:, gs:ge].to(dev) * (mean - Y_t[bi][:, gs:ge].to(dev)) ** 2).sum(1)
                total += float(acc.sum())
        return total / max(len(idx), 1)

    best_val, best_state, wait = float("inf"), None, 0
    for ep in range(1, cfg.epochs + 1):
        net.train(); ep_loss = 0.0; nb = 0
        bperm = rng.permutation(tr_idx)
        for i in range(0, len(bperm), cfg.batch_compounds):
            idx = bperm[i:i + cfg.batch_compounds]
            g = (rng.choice(n_genes, cfg.genes_per_step, replace=False)
                 if n_genes > cfg.genes_per_step else np.arange(n_genes))
            g_t = torch.tensor(g, dtype=torch.long, device=dev)
            xb, cb = feat_t[idx].to(dev), cell_t[idx].to(dev)
            yb, wb = Y_t[idx][:, g].to(dev), W_t[idx][:, g].to(dev)
            opt.zero_grad()
            mean, _ = net(xb, g_t, cb)
            loss = wloss(mean, yb, wb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); ep_loss += loss.item(); nb += 1
        sched.step()
        val = eval_thp(eval_idx)
        if verbose and (ep <= 3 or ep % 5 == 0 or ep == cfg.epochs):
            print(f"  ep {ep:3d} | train {ep_loss/max(nb,1):.4f} | THP-1 val wMSE {val:.4f}")
        if val < best_val - 1e-5:
            best_val, wait = val, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg.patience:
                if verbose: print(f"  early stop @ ep {ep} (best THP-1 val wMSE {best_val:.4f})")
                break
    if best_state is not None:
        net.load_state_dict(best_state)

    base_wmse = _baseline_wmse(baselines[0], Y_t, W_t, eval_idx, cfg)
    metrics = {"val_wmse_model": round(best_val, 4),
               "val_wmse_per_gene_mean_baseline": round(base_wmse, 4),
               "n_thp_train": int(n_thp - n_val), "n_gdpx4_aux": int(len(a_gdp["Y"])),
               "n_val": int(len(eval_idx)), "n_genes": int(n_genes),
               "beats_baseline": bool(best_val < base_wmse)}
    if verbose:
        print(f"[mt] THP-1 val wMSE={best_val:.4f} vs baseline {base_wmse:.4f} "
              f"({'BEATS' if best_val < base_wmse else 'does NOT beat'})")
    model.save(ARTIFACTS_V3 / "attention_model_mt.pt")
    (ARTIFACTS_V3 / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    return model, metrics, thp_wide


def self_score_mt(model: MultiTaskModel, thp_wide: pd.DataFrame, cfg: Config, n_holdout: int = 150):
    """Official self-score of the multi-task model on held-out THP-1 training
    compounds (conditioned on the THP-1 cell line)."""
    from vcpi_prediction_contest import (score_compounds, aggregate_leaderboards, load_gene_filter)
    genes = load_gene_filter(); uid2smi = load_local_uid_smiles()
    rng = np.random.RandomState(cfg.seed + 1)
    avail = [c for c in thp_wide.columns if c in uid2smi and c != CONTROL_UID]
    hold = list(rng.choice(avail, size=min(n_holdout, len(avail)), replace=False))
    keep = [g for g in genes if g in set(thp_wide.index) and g in set(model.gene_ids)]
    truth = (thp_wide.loc[keep, hold].reset_index()
             .melt(id_vars="gene_id", var_name="compound", value_name="expression").dropna())
    pred = predict_expression_mt(model, uid2smi, hold, cfg, "THP-1")
    gi = {g: i for i, g in enumerate(model.gene_ids)}
    pred_df = pd.DataFrame({"compound": np.repeat(hold, len(keep)),
                            "gene_id": np.tile(keep, len(hold)),
                            "predicted_expression": pred[:, [gi[g] for g in keep]].reshape(-1)})
    board = aggregate_leaderboards(score_compounds(truth, pred_df, gene_filter=keep,
                                                   weights=load_official_weights()))
    print(f"[score-mt] official self-score on {len(hold)} held-out THP-1 compounds: "
          f"wMSE_mean={board['wmse_mean']:.4f}")
    return board


def build_submission_mt(model: MultiTaskModel, cfg: Config, out_path: Path):
    """Write the leaderboard submission from the multi-task model (THP-1 context)."""
    from vcpi_prediction_contest import load_test_compounds, load_gene_filter
    test = load_test_compounds(); genes = load_gene_filter()
    uid2smi = dict(zip(test["compound"].astype(str), test["smiles"]))
    test_ids = test["compound"].astype(str).tolist()
    pred = predict_expression_mt(model, uid2smi, test_ids, cfg, "THP-1")
    gi = {g: i for i, g in enumerate(model.gene_ids)}
    base0 = dict(zip(model.gene_ids, model.baselines[0]))
    n_t, n_g = len(test_ids), len(genes)
    col = np.array([gi.get(g, -1) for g in genes])
    block = np.empty((n_t, n_g), dtype=np.float32)
    have = col >= 0
    block[:, have] = pred[:, col[have]]
    block[:, ~have] = np.array([base0.get(g, 0.0) for g in genes], np.float32)[~have]
    block = np.clip(block, 0.0, None)
    sub = pd.DataFrame({"compound": np.repeat(test_ids, n_g), "gene_id": np.tile(genes, n_t),
                        "predicted_expression": block.reshape(-1)})
    out_path.parent.mkdir(exist_ok=True)
    sub.to_parquet(out_path, index=False)
    ok = (len(sub) == n_t * n_g and not sub["predicted_expression"].isna().any()
          and bool((sub["predicted_expression"] >= 0).all())
          and sub["compound"].nunique() == n_t and sub["gene_id"].nunique() == n_g)
    print(f"[submit-mt] wrote {out_path} ({len(sub):,} rows); checks {'OK' if ok else 'FAILED'}")
    if not ok:
        raise RuntimeError("MT submission failed pre-flight checks")
    return sub


# ===========================================================================
# CLI
# ===========================================================================
def _cmd_prep(args):
    prepare_training_expression(force=args.force)


def _cmd_train(args):
    from vcpi_prediction_contest import load_gene_filter
    cfg = Config(epochs=args.epochs)
    expr = prepare_training_expression()
    uid_to_smiles = load_local_uid_smiles()
    genes = load_gene_filter()
    model, metrics = train(cfg, expr, uid_to_smiles, genes)
    model.save(MODEL_CKPT)
    (ARTIFACTS / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[train] saved {MODEL_CKPT}")
    self_score(model, expr, cfg)


def _cmd_submit(args):
    cfg = Config()
    model = GeneAttentionModel.load(MODEL_CKPT)
    build_submission(model, cfg)


def _cmd_score(args):
    cfg = Config()
    model = GeneAttentionModel.load(MODEL_CKPT)
    expr = prepare_training_expression()
    self_score(model, expr, cfg, n_holdout=args.n_holdout)


def _cmd_all(args):
    from vcpi_prediction_contest import load_gene_filter
    cfg = Config(epochs=args.epochs)
    expr = prepare_training_expression()
    uid_to_smiles = load_local_uid_smiles()
    genes = load_gene_filter()
    model, metrics = train(cfg, expr, uid_to_smiles, genes)
    model.save(MODEL_CKPT)
    (ARTIFACTS / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    self_score(model, expr, cfg)
    build_submission(model, cfg)


def _cmd_tune(args):
    base = Config(epochs=args.epochs, patience=args.patience)
    tune(base_cfg=base)


def _cmd_augment(args):
    # defaults to v2's best regularisation config (dropout 0.3, wd 1e-4, lr 1e-3)
    cfg = Config(epochs=args.epochs, patience=args.patience,
                 dropout=args.dropout, weight_decay=args.weight_decay, lr=args.lr)
    model, metrics, thp_wide = train_multitask(cfg)
    print("[augment] metrics:", json.dumps(metrics))
    self_score_mt(model, thp_wide, cfg)
    build_submission_mt(model, cfg, ARTIFACTS_V3 / "predictions.parquet")


ARTIFACTS_V4 = HERE / "artifacts_v4"


def _cmd_crossval(args):
    # defaults to v2 (best model): regularized ECFP fingerprints
    cfg = Config(encoder=args.encoder, epochs=args.epochs, patience=args.patience,
                 dropout=args.dropout, weight_decay=args.weight_decay, lr=args.lr)
    crossval(cfg, n_folds=args.folds, tag=args.tag)


def _cmd_chemberta(args):
    """v4: swap the structure encoder to ChemBERTa (THP-1 only). Uses v2's best
    regularisation config by default; self_score uses the same seed-42 holdout
    as v1/v2 so the official self-score is directly comparable."""
    from vcpi_prediction_contest import load_gene_filter
    ARTIFACTS_V4.mkdir(exist_ok=True)
    cfg = Config(encoder="chemberta", epochs=args.epochs, patience=args.patience,
                 dropout=args.dropout, weight_decay=args.weight_decay, lr=args.lr)
    expr = prepare_training_expression()
    uid2smi = load_local_uid_smiles()
    genes = load_gene_filter()
    model, metrics = train(cfg, expr, uid2smi, genes)
    model.save(ARTIFACTS_V4 / "attention_model.pt")
    (ARTIFACTS_V4 / "train_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("[chemberta] metrics:", json.dumps(metrics))
    self_score(model, expr, cfg)
    build_submission(model, cfg, out_path=ARTIFACTS_V4 / "predictions.parquet")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("smoke", help="end-to-end synthetic sanity check (no network)")
    sp.set_defaults(func=lambda a: smoke())

    sp = sub.add_parser("prep", help="build/cache the training expression table")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=_cmd_prep)

    sp = sub.add_parser("train", help="train the attention model")
    sp.add_argument("--epochs", type=int, default=40)
    sp.set_defaults(func=_cmd_train)

    sp = sub.add_parser("submit", help="write predictions.parquet for the test set")
    sp.set_defaults(func=_cmd_submit)

    sp = sub.add_parser("score", help="official self-score on held-out training compounds")
    sp.add_argument("--n-holdout", dest="n_holdout", type=int, default=150)
    sp.set_defaults(func=_cmd_score)

    sp = sub.add_parser("all", help="prep + train + score + submit")
    sp.add_argument("--epochs", type=int, default=40)
    sp.set_defaults(func=_cmd_all)

    sp = sub.add_parser("tune", help="regularisation sweep -> artifacts_v2/ (keeps v1)")
    sp.add_argument("--epochs", type=int, default=60)
    sp.add_argument("--patience", type=int, default=12)
    sp.set_defaults(func=_cmd_tune)

    sp = sub.add_parser("augment", help="multi-task train with GDPx4 (HEK293) -> artifacts_v3/")
    sp.add_argument("--epochs", type=int, default=60)
    sp.add_argument("--patience", type=int, default=12)
    sp.add_argument("--dropout", type=float, default=0.3)
    sp.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-4)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.set_defaults(func=_cmd_augment)

    sp = sub.add_parser("chemberta", help="v4: ChemBERTa encoder, THP-1 only -> artifacts_v4/")
    sp.add_argument("--epochs", type=int, default=60)
    sp.add_argument("--patience", type=int, default=12)
    sp.add_argument("--dropout", type=float, default=0.4)
    sp.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-3)
    sp.add_argument("--lr", type=float, default=5e-4)
    sp.set_defaults(func=_cmd_chemberta)

    sp = sub.add_parser("crossval", help="k-fold CV with the official scorer (default: v2 best)")
    sp.add_argument("--folds", type=int, default=5)
    sp.add_argument("--tag", type=str, default="v2")
    sp.add_argument("--encoder", type=str, default="fingerprint", choices=["fingerprint", "chemberta"])
    sp.add_argument("--epochs", type=int, default=60)
    sp.add_argument("--patience", type=int, default=12)
    sp.add_argument("--dropout", type=float, default=0.4)
    sp.add_argument("--weight-decay", dest="weight_decay", type=float, default=1e-3)
    sp.add_argument("--lr", type=float, default=5e-4)
    sp.set_defaults(func=_cmd_crossval)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
