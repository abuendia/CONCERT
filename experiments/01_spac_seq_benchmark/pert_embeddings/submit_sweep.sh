#!/bin/bash
# Submit the perturbation-embedding benchmark on SPAC-seq: for every variant and regime, one
# training job and the matching evaluation job(s), chained with --dependency=afterok.
#
#   bash submit_sweep.sh                    # defaults below
#   EMBEDDINGS="esm2 string_gnn" REGIMES=unseen SEEDS="42 43 44" bash submit_sweep.sh
#   REGIMES=heldout N_FOLDS=5 bash submit_sweep.sh   # needs build_heldout_folds.py output
#   DRY_RUN=1 bash submit_sweep.sh          # print the sbatch commands only
#
# Variants per seed:
#   baseline                                  free nn.Embedding (retrained, same pipeline)
#   <emb> frozen_proj none                    identity only through the embedding
#   <emb> hybrid      none                    embedding + zero-init free residual
#   <emb> frozen_proj shuffle                 control: rows permuted among perturbations
#   <emb> frozen_proj random                  control: random rows of the same dim/coverage
# (controls only for the first embedding in EMBEDDINGS unless CONTROLS_ALL=1)
#
# Results: ${OUTPUT_ROOT}/pert_emb/<regime>/<variant>/{model.pt, eval/}; compare with
#   python compare_variants.py --root ${OUTPUT_ROOT}/pert_emb
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${HERE}/../../../config/paths.sh"

EMBEDDINGS="${EMBEDDINGS:-esm2 genept_ada_conservative string_gnn}"
REGIMES="${REGIMES:-seen unseen}"
SEEDS="${SEEDS:-42}"
MODES="${MODES:-frozen_proj hybrid}"
N_FOLDS="${N_FOLDS:-5}"
CONTROLS_ALL="${CONTROLS_ALL:-0}"
EVAL_SH="${HERE}/../evaluation/evaluate.sh"
EXPORT="ALL,CODEBASE_ROOT=${CODEBASE_ROOT}"

submit() {  # echo or run sbatch; prints the job id
    if [ "${DRY_RUN:-0}" = "1" ]; then echo "sbatch $*" >&2; echo "DRYRUN"; return; fi
    sbatch --parsable "$@"
}

run_variant() {  # regime emb mode control seed [fold]
    local regime=$1 emb=$2 mode=$3 control=$4 seed=$5 fold=${6:-0} variant
    if [ "$emb" = "baseline" ]; then variant="baseline__s${seed}"; else variant="${emb}__${mode}__${control}__s${seed}"; fi
    local rdir="$regime"; [ "$regime" = "heldout" ] && rdir="heldout_f${fold}"
    local out="${OUTPUT_ROOT}/pert_emb/${rdir}/${variant}"
    mkdir -p "${out}"
    local jid
    jid=$(submit --export="${EXPORT}" -J "pe_tr_${rdir}_${variant}" -o "${out}/train_%j.out" -e "${out}/train_%j.err" \
        "${HERE}/train_pert_emb.sh" "$regime" "$emb" "$mode" "$control" "$seed" "$fold")
    local dep=(); [ "$jid" != "DRYRUN" ] && dep=(--dependency=afterok:"${jid}")
    local ev_export="${EXPORT},MODEL=${out}/model.pt,EVAL_OUT=${out}/eval/${regime}"
    if [ "$regime" = "heldout" ]; then
        # score only this fold's knockouts, with the cross-slide scorer (same units, same truth)
        local hfile="${HOLDOUT_COORDS}/holdout_spac_heldout_f${fold}.json"
        [ -f "$hfile" ] || { echo "[FATAL] $hfile missing (run build_heldout_folds.py)"; exit 1; }
        local units
        units=$(python3 -c "import json,sys;print(' '.join(json.load(open(sys.argv[1]))['eval_units']))" "$hfile")
        # sbatch --export splits on commas, not spaces, so the unit list survives as one value
        submit "${dep[@]}" --export="${ev_export},EVAL_UNITS=${units}" -J "pe_ev_${rdir}_${variant}" \
            -o "${out}/eval_%j.out" -e "${out}/eval_%j.err" "${EVAL_SH}" unseen >/dev/null
    elif [ "$regime" = "seen" ]; then
        submit "${dep[@]}" --array=1-5 --export="${ev_export}" -J "pe_ev_${regime}_${variant}" \
            -o "${out}/eval_%A_%a.out" -e "${out}/eval_%A_%a.err" "${EVAL_SH}" seen >/dev/null
    else
        submit "${dep[@]}" --export="${ev_export}" -J "pe_ev_${regime}_${variant}" \
            -o "${out}/eval_%j.out" -e "${out}/eval_%j.err" "${EVAL_SH}" unseen >/dev/null
    fi
    echo "submitted ${rdir}/${variant} (train job ${jid})"
}

first_emb="${EMBEDDINGS%% *}"
for seed in $SEEDS; do
    for regime in $REGIMES; do
        folds=0; [ "$regime" = "heldout" ] && folds=$(seq 0 $((N_FOLDS - 1)))
        for fold in $folds; do
            run_variant "$regime" baseline - - "$seed" "$fold"
            for emb in $EMBEDDINGS; do
                for mode in $MODES; do run_variant "$regime" "$emb" "$mode" none "$seed" "$fold"; done
                if [ "$emb" = "$first_emb" ] || [ "$CONTROLS_ALL" = "1" ]; then
                    run_variant "$regime" "$emb" frozen_proj shuffle "$seed" "$fold"
                    run_variant "$regime" "$emb" frozen_proj random "$seed" "$fold"
                fi
            done
        done
    done
done
