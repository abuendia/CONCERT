"""
Pretrained gene / protein embeddings as the perturbation identity
=================================================================

Baseline CONCERT gives every perturbation code its own free vector
(`nn.Embedding(n_pert, encoder_dim)` inside LordEncoder). This module replaces that lookup with
an encoder driven by a FIXED prior table -- one row per perturbation code, taken from a gene or
protein embedding (e.g. the BoevaLab Gene-Embedding-Hub) -- mapped to `encoder_dim` by a small
trainable projection:

    frozen_proj :  e(p) = proj(prior[p])                     (identity only through the prior)
    hybrid      :  e(p) = proj(prior[p]) + residual[p]       (residual is a zero-initialised
                                                              free vector, as in the baseline)

Perturbations with no prior row (gene missing from the embedding / no ortholog) fall back to a
free learned vector (`missing="learned"`, i.e. exactly the baseline treatment) or to proj(0)
(`missing="zero"`). Code 0 is the reserved basal slot; it gets a zero prior row and is never
applied to reconstruction (f_pert is gated by is_real_KO).

The module exposes `.weight` -> (n_pert, encoder_dim), the full projected table, because
concert_spac.py reads `s_encoder["perturbation"].weight` in several places (paracrine term,
niche-FiLM regulariser, counterfactual shifts).

Checkpoint sidecar
------------------
Training writes `pert_embedding.npz` (prior, has_prior, labels) and `pert_embedding.json`
(module config + coverage report) next to model.pt. The prior is also a registered buffer, so it
is in the state_dict; the sidecar exists so that evaluation can BUILD the right module before
`load_model` (`kwargs_from_checkpoint`).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

SIDECAR_NPZ = "pert_embedding.npz"
SIDECAR_JSON = "pert_embedding.json"
VALID_MODES = ("frozen_proj", "hybrid")
VALID_MISSING = ("learned", "zero")
VALID_CONTROLS = ("none", "random", "shuffle")


class PretrainedPertEmbedding(nn.Module):
    """Drop-in replacement for `nn.Embedding` over perturbation codes, driven by a prior table."""

    def __init__(
        self,
        prior: np.ndarray,
        has_prior: np.ndarray,
        out_dim: int,
        mode: str = "frozen_proj",
        hidden: int = 256,
        dropout: float = 0.1,
        missing: str = "learned",
        train_mask: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        if mode not in VALID_MODES:
            raise ValueError(f"pert_emb_mode must be one of {VALID_MODES}, got {mode!r}")
        if missing not in VALID_MISSING:
            raise ValueError(f"pert_emb_missing must be one of {VALID_MISSING}, got {missing!r}")
        prior = np.asarray(prior, dtype=np.float32)
        has_prior = np.asarray(has_prior, dtype=bool)
        if prior.ndim != 2 or prior.shape[0] != has_prior.shape[0]:
            raise ValueError(f"prior {prior.shape} / has_prior {has_prior.shape} misaligned")
        prior = np.where(has_prior[:, None], prior, 0.0).astype(np.float32)

        self.num_embeddings, self.in_dim = prior.shape
        self.embedding_dim = int(out_dim)
        self.mode, self.missing = mode, missing
        self.register_buffer("prior", torch.from_numpy(prior))
        self.register_buffer("has_prior", torch.from_numpy(has_prior))
        # train_mask[c] = False for codes with no training cells (held-out genes): their free
        # residual is masked out, so it stays at its zero init (zero gradient, and Adam's weight
        # decay of a zero parameter is zero) and the code is represented by its prior alone.
        tm = np.ones(len(has_prior), dtype=bool) if train_mask is None else np.asarray(train_mask, bool)
        if tm.shape != has_prior.shape:
            raise ValueError(f"train_mask {tm.shape} vs {has_prior.shape}")
        self.register_buffer("train_mask", torch.from_numpy(tm))

        layers = [nn.LayerNorm(self.in_dim)]
        if hidden and hidden > 0:
            layers += [nn.Linear(self.in_dim, hidden), nn.GELU(), nn.Dropout(dropout),
                       nn.Linear(hidden, self.embedding_dim)]
        else:
            layers += [nn.Linear(self.in_dim, self.embedding_dim)]
        self.proj = nn.Sequential(*layers)

        n_missing = int((~has_prior).sum())
        need_free = mode == "hybrid" or (missing == "learned" and n_missing > 0)
        self.free: Optional[nn.Embedding] = (
            nn.Embedding(self.num_embeddings, self.embedding_dim) if need_free else None)
        if self.free is not None and mode == "hybrid":
            # Residual starts at 0 so training begins from the pure-prior model. LordEncoder's
            # init_weights only touches nn.Linear, so this survives its .apply().
            nn.init.zeros_(self.free.weight)

    def table(self) -> torch.Tensor:
        """(n_pert, out_dim) projected embedding of every code (cheap: n_pert ~ a few hundred)."""
        out = self.proj(self.prior)
        if self.free is not None:
            f = self.free.weight
            if self.mode == "hybrid":
                out = out + f * self.train_mask.unsqueeze(-1).to(f.dtype)
            else:  # frozen_proj + missing='learned': free vector only where there is no prior
                out = torch.where(self.has_prior.unsqueeze(-1), out, f)
        return out

    @property
    def weight(self) -> torch.Tensor:  # nn.Embedding compatibility
        return self.table()

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        return self.table()[idx.long()]

    def extra_repr(self) -> str:
        return (f"n={self.num_embeddings}, in={self.in_dim}, out={self.embedding_dim}, "
                f"mode={self.mode}, missing={self.missing}, "
                f"with_prior={int(self.has_prior.sum())}, "
                f"untrained_codes={int((~self.train_mask).sum())}")


# ---------------------------------------------------------------------------------------------
# Building the code-aligned prior from a symbol-keyed table
# ---------------------------------------------------------------------------------------------
def load_symbol_table(path: str) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Read a table written by build_pert_embedding_table.py -> (symbols, emb, meta)."""
    z = np.load(path, allow_pickle=False)
    symbols = np.asarray(z["symbols"]).astype(str)
    emb = np.asarray(z["embeddings"], dtype=np.float32)
    meta = json.loads(str(z["meta"])) if "meta" in z.files else {}
    return symbols, emb, meta


def align_to_pert_map(
    pert_map: Dict[str, int],
    table_path: str,
    control: str = "none",
    seed: int = 0,
    standardize: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Row-align a symbol table to CONCERT's perturbation codes.

    Returns prior (n_codes, D), has_prior (n_codes,), report. Code 0 (basal slot) never has a
    prior. `control` replaces the biology in the prior while keeping its shape/coverage:
      random  -- iid N(0,1) rows (same D, same coverage): does the projection alone help?
      shuffle -- rows permuted among covered perturbations: does the gene-to-row match matter?
    """
    if control not in VALID_CONTROLS:
        raise ValueError(f"pert_emb_control must be one of {VALID_CONTROLS}, got {control!r}")
    symbols, emb, meta = load_symbol_table(table_path)
    if standardize:
        # Column z-score over the whole table (all genes the embedding covers), so the scale does
        # not depend on which perturbations happen to be in this run's vocabulary.
        mu, sd = emb.mean(0, keepdims=True), emb.std(0, keepdims=True)
        emb = (emb - mu) / np.where(sd > 1e-8, sd, 1.0)
    # Case-insensitive lookup, exact match preferred.
    exact = {s: i for i, s in enumerate(symbols)}
    upper: Dict[str, int] = {}
    for i, s in enumerate(symbols):
        upper.setdefault(s.upper(), i)

    n_codes = max(pert_map.values()) + 1
    prior = np.zeros((n_codes, emb.shape[1]), dtype=np.float32)
    has_prior = np.zeros(n_codes, dtype=bool)
    labels = np.array([""] * n_codes, dtype=object)
    missing = []
    for label, code in pert_map.items():
        labels[code] = label
        if code == 0:
            continue
        i = exact.get(label, upper.get(str(label).upper()))
        if i is None:
            missing.append(label)
            continue
        prior[code] = emb[i]
        has_prior[code] = True

    # Perturbations that share an IDENTICAL prior row (e.g. mouse H2 paralogs that all map to the
    # same averaged human HLA set) are indistinguishable under frozen_proj -- use hybrid for those.
    groups: Dict[bytes, list] = {}
    for code in np.where(has_prior)[0]:
        groups.setdefault(prior[code].tobytes(), []).append(str(labels[code]))
    shared = sorted((sorted(g) for g in groups.values() if len(g) > 1), key=len, reverse=True)
    if shared:
        logging.warning("[pert_emb] %d groups of perturbations share an identical prior row "
                        "(indistinguishable under frozen_proj): %s", len(shared),
                        "; ".join(",".join(g) for g in shared[:5]))

    rng = np.random.default_rng(seed)
    covered = np.where(has_prior)[0]
    if control == "random":
        # One random row per DISTINCT prior row, so perturbations that share a prior keep sharing
        # it (the control must not gain separability the real embedding lacks).
        _, inv = np.unique(prior[covered], axis=0, return_inverse=True)
        rand = rng.standard_normal((int(inv.max()) + 1, prior.shape[1])).astype(np.float32)
        prior[covered] = rand[inv.reshape(-1)]
    elif control == "shuffle":
        prior[covered] = prior[rng.permutation(covered)]

    n_real = n_codes - 1
    report = {
        "table": str(table_path),
        "table_meta": meta,
        "control": control,
        "dim": int(prior.shape[1]),
        "n_real_perts": int(n_real),
        "n_with_prior": int(has_prior.sum()),
        "coverage": float(has_prior.sum() / max(n_real, 1)),
        "missing": sorted(missing),
        "shared_prior_groups": shared,
    }
    logging.info("[pert_emb] %s: %d/%d real perturbations have a prior (%.1f%%), dim=%d, control=%s",
                 Path(table_path).name, report["n_with_prior"], n_real, 100 * report["coverage"],
                 report["dim"], control)
    if missing:
        logging.info("[pert_emb] no prior for %d perturbations (e.g. %s)", len(missing),
                     ", ".join(sorted(missing)[:15]))
    return prior, has_prior, {**report, "labels": labels.tolist()}


def save_sidecar(outdir: Path, prior: np.ndarray, has_prior: np.ndarray, module_cfg: dict,
                 report: dict, train_mask: Optional[np.ndarray] = None) -> None:
    outdir = Path(outdir)
    labels = np.asarray(report.get("labels", []), dtype=str)
    tm = np.ones(len(has_prior), bool) if train_mask is None else np.asarray(train_mask, bool)
    np.savez_compressed(outdir / SIDECAR_NPZ, prior=prior.astype(np.float32),
                        has_prior=has_prior.astype(bool), labels=labels, train_mask=tm)
    report = {**report, "untrained_codes": [str(labels[i]) for i in np.where(~tm)[0]]
              if len(labels) == len(tm) else int((~tm).sum())}
    rep = {k: v for k, v in report.items() if k != "labels"}
    (outdir / SIDECAR_JSON).write_text(json.dumps({"module": module_cfg, "report": rep}, indent=2))
    logging.info("[pert_emb] saved %s + %s -> %s", SIDECAR_NPZ, SIDECAR_JSON, outdir)


def kwargs_from_checkpoint(model_file: str) -> dict:
    """CONCERT(**kwargs) entries needed to rebuild a pert-embedding model for `model_file`.

    Returns {} for baseline checkpoints (no sidecar), so callers can always `extra.update(...)`.
    """
    d = Path(model_file).parent
    if not (d / SIDECAR_JSON).exists():
        return {}
    cfg = json.loads((d / SIDECAR_JSON).read_text())["module"]
    z = np.load(d / SIDECAR_NPZ, allow_pickle=False)
    logging.info("[pert_emb] checkpoint uses pretrained perturbation embedding: %s", cfg)
    extra = {"train_mask": z["train_mask"]} if "train_mask" in z.files else {}
    return {"pert_embedding": dict(prior=z["prior"], has_prior=z["has_prior"], **extra, **cfg)}
