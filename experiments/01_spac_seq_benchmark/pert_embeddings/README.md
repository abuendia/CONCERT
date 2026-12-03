# Perturbation identity from gene / protein embeddings (SPAC-seq)

Baseline CONCERT gives every knockout a free learned vector: `nn.Embedding(n_pert, 256)` in
`LordEncoder.s_encoder["perturbation"]` (`models/concert_benchmark/lord_batch.py`), indexed by
the integer code in `pert_map.json` (code 0 = basal/control/unassigned slot; real KOs sorted to
1..K). That vector is the *only* perturbation-specific input: it feeds `f_pert` (the gene-space
shift), the spatial effect field's per-perturbation lengthscale, the niche-FiLM gain and gamma heads.

This experiment replaces that lookup with `PretrainedPertEmbedding`
(`models/concert_benchmark/pert_embedding.py`):

| `--pert_emb_mode` | perturbation vector |
|---|---|
| `frozen_proj` | `MLP(LayerNorm(prior[gene]))`: identity only through the fixed embedding |
| `hybrid` | `MLP(prior[gene]) + residual[gene]` (residual is free, zero-initialised) |

Genes without a prior (no human ortholog / not in the embedding) fall back to a free vector
(`--pert_emb_missing learned`, the default). `--pert_emb_control shuffle|random` gives the negative
controls: rows permuted among knockouts, or random rows with the same dimension and the same
shared-row structure.

Priors come from the [BoevaLab Gene-Embedding-Hub](https://huggingface.co/spaces/BoevaLab/Gene-Embedding-Hub)
(human, Ensembl-keyed). SPAC-seq targets are mouse symbols, mapped through MGI's mouse-human homology
report, with MGI synonyms for retired symbols and an upper-case fallback. Coverage of the 735
SPAC-seq targets: esm2 97.7%, genept_ada 98.1%, string_gnn 94.4%. The unmapped ones are mouse-only
H2 genes. Several H2 paralogs share the same averaged HLA prior, so `frozen_proj` cannot tell them
apart (the alignment logs these groups); `hybrid` can.

## Run

```bash
cd experiments/01_spac_seq_benchmark/pert_embeddings
# 1. embedding tables (CPU, minutes; --list shows all ~60 Hub embeddings)
python build_pert_embedding_table.py --embedding_id esm2 genept_ada_conservative string_gnn \
    --labels_from $CONCERT_DATA_DIR/spacseq/raw/raw_output_1-*.h5ad \
    --out_dir $CONCERT_DATA_DIR/pert_embeddings
# 2. train + evaluate every variant (baseline retrained with the same seed), chained in SLURM
DRY_RUN=1 bash submit_sweep.sh          # inspect first
SEEDS="42 43 44" bash submit_sweep.sh
# 3. paired comparison vs baseline (per-knockout macro LFC Spearman / RMSE, Wilcoxon)
python compare_variants.py --root $CONCERT_WORKDIR/pert_emb --out pert_emb_summary.csv
```

One variant by hand: `sbatch train_pert_emb.sh unseen esm2 hybrid none 42`, then
`MODEL=<out>/model.pt EVAL_OUT=<out>/eval/unseen sbatch ../evaluation/evaluate.sh unseen`.

Training writes `pert_embedding.npz/json` next to `model.pt`. Every evaluation entry point
(`eval_spatial_counterfactual.py`, `make_umap.py`, `run_concert_spac.py --stage eval`) reads
that sidecar to rebuild the same module, so baseline checkpoints load unchanged.

## Held-out-gene regime (`heldout`)

In the within-niche and cross-slide tasks every evaluated knockout is seen in training, so a
prior can only act as a regulariser. The `heldout` regime removes a fold of knockouts from
training on **all five slides** and asks the model for them anyway:

```bash
python build_heldout_folds.py \
    --unseen_holdout $CONCERT_DATA_DIR/benchmark_assets/holdout_coords/holdout_spac_unseen.json \
    --eval_panel $CONCERT_DATA_DIR/spacseq/prepared/benchmark/eval_panel.json \
    --n_folds 5 --require_prior $CONCERT_DATA_DIR/pert_embeddings/*.npz \
    --out_dir $CONCERT_DATA_DIR/benchmark_assets/holdout_coords
REGIMES=heldout N_FOLDS=5 bash submit_sweep.sh
python compare_variants.py --root $CONCERT_WORKDIR/pert_emb --regime heldout
```

- The cross-slide panel's knockouts are split into stratified gene folds. Fold k's holdout is
  the cross-slide holdout (same unassigned source patch) plus `heldout_perts`: run_concert_spac.py
  drops every training cell with those labels, but keeps the labels in `pert_map.json` so
  evaluation can request them.
- Scoring is `evaluate.sh unseen` on the fold's units only (`EVAL_UNITS`): the same source cells
  and measured target-slide knockout cells as the cross-slide task. The only difference from
  cross-slide is that training never saw the knockout.
- A held-out code is represented by `proj(prior)` alone: its `hybrid` residual is masked and
  stays exactly 0 (`train_mask` in the sidecar).
- `--require_prior` keeps only knockouts that every compared embedding covers; `compare_variants`
  also restricts to the knockouts all variants have results for.
- Read it against the `shuffle` / `random` controls. The `baseline` row is a floor, not a
  competitor: a never-seen code in a free `nn.Embedding` is its random initial vector (moved
  slightly by the regularisers that average over all codes).
