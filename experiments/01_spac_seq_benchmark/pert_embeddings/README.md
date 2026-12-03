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

## What the existing benchmark can and cannot show

In both tasks every evaluated knockout is seen in training (within-niche: on the same slide;
cross-slide: on the other slides). A free embedding is therefore not handicapped, and a prior can
only help as a regulariser: for knockouts with small or few clones, and by sharing strength
between related genes. The case where a gene embedding should matter most is a knockout
**never seen in training**. That needs a new holdout (mask the KO on every slide) built with
`05_build_holdout_coords.py`'s format; it is not part of this setup.
