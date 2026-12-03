#!/bin/bash -l
#SBATCH -J concert_spac_pe
#SBATCH -p gpu
#SBATCH --mem=200G
#SBATCH --time 2-00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH -o concert_spac_pe_%j.out
#SBATCH -e concert_spac_pe_%j.err
#
# Train one SPAC-seq CONCERT variant whose perturbation identity comes from a pretrained
# gene/protein embedding (models/concert_benchmark/pert_embedding.py). Identical to
# ../train/train.sh (same configs/spacseq.yaml, same holdouts) except for the --pert_emb_* flags.
#
# Usage: sbatch train_pert_emb.sh <seen|unseen|heldout> <embedding_id|baseline> [mode] [control] [seed] [fold]
#   heldout       knockouts of gene fold <fold> removed from training on every slide
#                 (holdout_spac_heldout_f<fold>.json from build_heldout_folds.py)
#   embedding_id  a table built by build_pert_embedding_table.py: ${PERT_EMB_DIR}/<id>.npz
#                 "baseline" = the unchanged free nn.Embedding (retrained here, same seed, so
#                 the comparison does not mix in run-to-run noise from the released checkpoint)
#   mode          frozen_proj (default) | hybrid
#   control       none (default) | random | shuffle
#   seed          default 42 (the configs/spacseq.yaml seed)
#
# Writes ${OUTPUT_ROOT}/pert_emb/<regime>/<variant>/model.pt (+ pert_map.json, pert_embedding.*)

_PATHS="$(dirname "${BASH_SOURCE[0]}")/../../../config/paths.sh"
[ -f "$_PATHS" ] || _PATHS="${CODEBASE_ROOT:-}/config/paths.sh"
[ -f "$_PATHS" ] || { echo "[FATAL] cannot find config/paths.sh (sbatch --export=ALL,CODEBASE_ROOT=...)"; exit 1; }
source "$_PATHS"
activate_env

REGIME="${1:?usage: sbatch train_pert_emb.sh <seen|unseen|heldout> <embedding_id|baseline> [mode] [control] [seed] [fold]}"
EMB="${2:?embedding id or 'baseline'}"
MODE="${3:-frozen_proj}"
CONTROL="${4:-none}"
SEED="${5:-42}"
FOLD="${6:-0}"
PERT_EMB_DIR="${PERT_EMB_DIR:-${CONCERT_DATA_DIR}/pert_embeddings}"

if [ "$EMB" = "baseline" ]; then
    VARIANT="baseline__s${SEED}"
    PE_FLAGS=()
else
    TABLE="${PERT_EMB_DIR}/${EMB}.npz"
    [ -f "$TABLE" ] || { echo "[FATAL] embedding table missing: $TABLE (run build_pert_embedding_table.py)"; exit 1; }
    VARIANT="${EMB}__${MODE}__${CONTROL}__s${SEED}"
    PE_FLAGS=(--pert_emb_file "$TABLE" --pert_emb_mode "$MODE" --pert_emb_control "$CONTROL")
fi

MODEL_DIR="${CODEBASE_ROOT}/models/concert_benchmark"
if [ "$REGIME" = "heldout" ]; then
    OUT="${OUTPUT_ROOT}/pert_emb/heldout_f${FOLD}/${VARIANT}"
    HOLDOUT="${HOLDOUT_COORDS}/holdout_spac_heldout_f${FOLD}.json"
else
    OUT="${OUTPUT_ROOT}/pert_emb/${REGIME}/${VARIANT}"
    HOLDOUT="${HOLDOUT_COORDS}/holdout_spac_${REGIME}.json"
fi
FILES=$(for i in 1 2 3 4 5; do echo -n "${SPAC_SEQ_DIR}/raw_output_1-${i}.h5ad,"; done | sed 's/,$//')
[ -f "$HOLDOUT" ] || { echo "[FATAL] holdout file missing: $HOLDOUT"; exit 1; }
mkdir -p "$OUT"
cd "$MODEL_DIR"
# The LFC supervision (lfc_lambda > 0 in configs/spacseq.yaml) imports eval_utils from here.
export PYTHONPATH="${CODEBASE_ROOT}/benchmark_evaluation/scoring_helpers:${PYTHONPATH:-}"

echo "[$(date)] variant=${VARIANT} regime=${REGIME} -> ${OUT}"
python -u run_concert_spac.py --config configs/spacseq.yaml --stage train \
    --multi_sample_files "${FILES}" --outdir "$OUT" \
    --holdout_file "${HOLDOUT}" --resume "${RESUME:-False}" \
    --seed "${SEED}" "${PE_FLAGS[@]}"

echo "[$(date)] SPAC-seq ${REGIME} ${VARIANT} training finished -> ${OUT}"
