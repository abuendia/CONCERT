#!/usr/bin/env python3
"""
Compare perturbation-embedding variants against the baseline on the SPAC-seq benchmark.

Reads the per-record scores written by evaluation/evaluate.sh for every variant under
    <root>/<regime>/<variant>/eval/<regime>/
        patch/slide_<s>/lfc_scores.json                 (seen  = within-niche)
        unseen_pert/<gene>__slide_<s>/lfc_scores.json   (unseen = cross-slide)
and, for the held-out-gene regime (build_heldout_folds.py), pools the folds
    <root>/heldout_f<k>/<variant>/eval/heldout/unseen_pert/...
keeping in each fold only the knockouts that fold held out (pert_map.json "heldout_perts").
Each variant is paired with the baseline of the SAME seed on the shared records
(gene, slide, niche). The reported metrics are the benchmark's: LFC Spearman (higher is better)
and LFC RMSE = `lfc_dist` (lower is better), both macro-averaged per knockout as in the
manuscript, with a paired Wilcoxon signed-rank test over knockouts.

    python compare_variants.py --root $CONCERT_WORKDIR/pert_emb [--regime unseen] [--out summary.csv]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def load_records(eval_dir: Path, regime: str) -> pd.DataFrame:
    rows = []
    pattern = "patch/slide_*/lfc_scores.json" if regime == "seen" else "unseen_pert/*__slide_*/lfc_scores.json"
    for path in sorted(eval_dir.glob(pattern)):
        slide = path.parent.name.split("slide_")[-1]
        for gene, recs in json.loads(path.read_text()).get("L2", {}).items():
            for r in recs:
                ld = float(r.get("lfc_dist", np.nan))
                if not np.isfinite(ld):
                    continue
                rows.append(dict(gene=gene, slide=slide, niche=int(r.get("niche", -1)),
                                 rho=float(r.get("spearman", np.nan)), rmse=ld))
    return pd.DataFrame(rows)


def load_regime(root: Path, regime: str) -> dict[str, pd.DataFrame]:
    """variant name -> records. 'heldout' pools heldout_f*/ and keeps each fold's own genes."""
    recs: dict[str, list] = {}
    rdirs = sorted(root.glob("heldout_f*")) if regime == "heldout" else [root / regime]
    for rdir in rdirs:
        if not rdir.is_dir():
            continue
        for vdir in sorted(d for d in rdir.iterdir() if d.is_dir()):
            kind = "unseen" if regime == "heldout" else regime
            df = load_records(vdir / "eval" / regime, kind)
            if regime == "heldout" and len(df):
                pm = vdir / "pert_map.json"
                held = set(json.loads(pm.read_text()).get("heldout_perts", [])) if pm.exists() else set()
                if not held:
                    print(f"[heldout] {vdir}: no heldout_perts in pert_map.json -- skipped")
                    continue
                df = df[df.gene.isin(held)].assign(fold=rdir.name)
            if len(df):
                recs.setdefault(vdir.name, []).append(df)
    return {v: pd.concat(d, ignore_index=True) for v, d in recs.items()}


def split_variant(name: str) -> tuple[str, str]:
    """'esm2__hybrid__none__s42' -> ('esm2__hybrid__none', '42')."""
    stem, _, seed = name.rpartition("__s")
    return (stem, seed) if stem else (name, "")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--regime", choices=["seen", "unseen", "heldout", "all"], default="all")
    p.add_argument("--common_genes", action="store_true",
                   help="score every variant on the knockouts all variants have results for "
                        "(always on for heldout: variants differ in which genes have a prior)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    out_rows = []
    for regime in (["seen", "unseen", "heldout"] if a.regime == "all" else [a.regime]):
        recs = load_regime(a.root, regime)
        if not recs:
            continue
        if a.common_genes or regime == "heldout":
            common = set.intersection(*(set(df.gene) for df in recs.values()))
            recs = {v: df[df.gene.isin(common)] for v, df in recs.items()}
        rdir = a.root / regime
        bases = {split_variant(v)[1]: df for v, df in recs.items() if v.startswith("baseline")}
        if not bases:
            print(f"[{regime}] no baseline results under {rdir}")
        for variant, df in recs.items():
            stem, seed = split_variant(variant)
            base = bases.get(seed)
            row = dict(regime=regime, variant=stem, seed=seed, n_records=len(df),
                       n_knockouts=df.gene.nunique(),
                       rho=df.groupby("gene").rho.mean().mean(),
                       rmse=df.groupby("gene").rmse.mean().mean())
            if base is not None and not variant.startswith("baseline"):
                m = df.merge(base, on=["gene", "slide", "niche"], suffixes=("", "_b"))
                per_ko = m.groupby("gene")[["rho", "rho_b", "rmse", "rmse_b"]].mean()
                d_rho, d_rmse = per_ko.rho - per_ko.rho_b, per_ko.rmse - per_ko.rmse_b
                row.update(
                    n_paired=len(m),
                    d_rho=d_rho.mean(), d_rmse=d_rmse.mean(),
                    ko_win_rho=float((d_rho > 0).mean()), ko_win_rmse=float((d_rmse < 0).mean()),
                    p_rho=wilcoxon(d_rho).pvalue if (d_rho != 0).sum() > 5 else np.nan,
                    p_rmse=wilcoxon(d_rmse).pvalue if (d_rmse != 0).sum() > 5 else np.nan,
                )
            out_rows.append(row)

    if not out_rows:
        raise SystemExit(f"no evaluation results found under {a.root}")
    res = pd.DataFrame(out_rows).sort_values(["regime", "variant", "seed"])
    # Seed-averaged view when several seeds were run.
    num = [c for c in res.columns if c not in ("regime", "variant", "seed")]
    agg = res.groupby(["regime", "variant"])[num].mean(numeric_only=True)
    agg["n_seeds"] = res.groupby(["regime", "variant"]).size()
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.4f}".format):
        print(agg.reset_index().to_string(index=False))
    if a.out:
        res.to_csv(a.out, index=False)
        print(f"per-seed table -> {a.out}")


if __name__ == "__main__":
    main()
