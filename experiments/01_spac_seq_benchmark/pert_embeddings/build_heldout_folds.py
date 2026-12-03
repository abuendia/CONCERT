#!/usr/bin/env python3
"""
Held-out-gene regime: knockouts never seen in training, on any slide.

Splits the cross-slide evaluation panel (eval_panel.json, 85 knockout/target-slide units) into
K gene folds. Fold i's holdout file is the cross-slide holdout (holdout_spac_unseen.json: same
slide ids, same unassigned source patch that every method predicts from) with two changes:

  * "heldout_perts": the fold's knockouts. run_concert_spac.py drops EVERY training cell carrying
    these labels, on all five slides, but keeps the labels in the perturbation vocabulary, so the
    model is asked for a knockout whose only description is its embedding prior.
  * "ko": emptied. Knockouts outside the fold stay fully visible (they are not scored in this
    fold), instead of being masked on their target slide as in the cross-slide task.

Scoring reuses evaluation/evaluate.sh unseen on the fold's units only (EVAL_UNITS), so every
held-out unit is scored against exactly the same measured target-slide knockout cells and source
cells as in the cross-slide task. The two tasks differ only in what training saw.

    python build_heldout_folds.py \
        --unseen_holdout $CONCERT_DATA_DIR/benchmark_assets/holdout_coords/holdout_spac_unseen.json \
        --eval_panel $CONCERT_DATA_DIR/spacseq/prepared/benchmark/eval_panel.json \
        --n_folds 5 --require_prior $CONCERT_DATA_DIR/pert_embeddings/{esm2,string_gnn}.npz \
        --out_dir $CONCERT_DATA_DIR/benchmark_assets/holdout_coords

--require_prior keeps only knockouts that every listed embedding covers, so all variants are
scored on the same genes (a knockout with no prior has nothing to predict from).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--unseen_holdout", type=Path, required=True)
    p.add_argument("--eval_panel", type=Path, required=True)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--require_prior", type=Path, nargs="*", default=[],
                   help="embedding tables (.npz from build_pert_embedding_table.py)")
    p.add_argument("--out_dir", type=Path, required=True)
    a = p.parse_args()

    base = json.loads(a.unseen_holdout.read_text())
    units = json.loads(a.eval_panel.read_text())["eval_units"]
    genes = {}
    for u in units:  # one unit per knockout in the SPAC-seq panel; keep the largest if repeated
        g = str(u["gene"])
        if g not in genes or u["n_ko_total"] > genes[g]["n_ko_total"]:
            genes[g] = u

    dropped = []
    for t in a.require_prior:
        covered = {s.upper() for s in np.load(t, allow_pickle=False)["symbols"].astype(str)}
        for g in sorted(genes):
            if g.upper() not in covered:
                dropped.append((g, t.name))
                genes.pop(g)
    if dropped:
        print(f"dropped {len(dropped)} knockouts without a prior: {dropped}")

    # Stratified split: rank by total KO cells, shuffle within blocks of n_folds, deal round-robin,
    # so every fold gets a similar mix of large and small knockouts.
    rng = np.random.default_rng(a.seed)
    ranked = sorted(genes, key=lambda g: (-genes[g]["n_ko_total"], g))
    folds = [[] for _ in range(a.n_folds)]
    for start in range(0, len(ranked), a.n_folds):
        block = ranked[start:start + a.n_folds]
        for k, g in zip(rng.permutation(a.n_folds), block):
            folds[k].append(g)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    for i, fold in enumerate(folds):
        fold = sorted(fold)
        out = {
            **{k: v for k, v in base.items() if k not in ("ko", "regime")},
            "regime": "heldout",
            "ko": {},
            "heldout_perts": fold,
            "fold": i,
            "n_folds": a.n_folds,
            "eval_units": [f"{g}@{genes[g]['target_slide']}" for g in fold],
        }
        path = a.out_dir / f"holdout_spac_heldout_f{i}.json"
        path.write_text(json.dumps(out))
        print(f"fold {i}: {len(fold):3d} knockouts, {sum(genes[g]['n_ko_total'] for g in fold):7d} "
              f"KO cells removed from training -> {path}")


if __name__ == "__main__":
    main()
