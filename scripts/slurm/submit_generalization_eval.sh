#!/bin/bash
# Inference-only CY-Bench evaluation of trained checkpoints (no pretraining; run on a login node: it only calls sbatch): default TabICL (single
# pass) and a trained model (by default our final model, exp_8: log-uniform + TSUM + irrigation map, seeds 0-2, single pass), CY-Bench
# walk-forward without vpd/ndvi/drainage_class, no HPO, no mRMR (like the main comparison). One GPU job per setting over COUNTRIES
# (run_europe.sh), then a summary job.
#
#   CROP=maize COUNTRIES="US SN ZA" NAME=exp_11_new_regions bash scripts/slurm/submit_generalization_eval.sh
#   CROP=wheat NAME=exp_12_wheat bash scripts/slurm/submit_generalization_eval.sh        # the 18 European countries (needs yield_quality_wheat_* files)
#   CROP=maize NAME=exp_16_modality_order ORDER_SEED=1 bash ...                           # feature groups in a random order (seed 1), tags *_order1
#   CROP=maize NAME=exp_19_midseason HORIZON=middle-of-season bash ...                    # mid-season prediction
#   CROP=wheat NAME=exp_20_scm_mix_wheat CKPT_EXP=exp_20_scm_mix_25 CKPT_TAG=mix SKIP_DEFAULT=1 bash ...   # another trained model
# Environment: CROP, COUNTRIES (default: the 18 European countries), NAME, SEEDS ("0 1 2"), TIME (12:00:00), SBATCH ("echo sbatch" = dry run),
#   CKPT_EXP / CKPT_TAG (checkpoints $ROOT/nanotabicl/$CKPT_EXP/${CKPT_TAG}_seed$s/last.pt; default exp_8_irrigation_map_tsum / wofost),
#   OUT_TAG (benchmark tag prefix of the trained model; default $CKPT_TAG), SKIP_DEFAULT=1 (no default TabICL run), SKIP_TRAINED=1,
#   HORIZON (eos), ORDER_SEED (TNP_GROUP_ORDER_SEED: feature groups in a random order; adds _order$ORDER_SEED to the tags, before _seed).
#   AFTER=<jobid[:jobid...]> (the jobs wait for these, e.g. the training runs). MEM (host memory per job, e.g. 120G: the US walk-forward
#   falls back to CPU and needs more than run_europe.sh's 64G). CKPT=<checkpoint> (one run of that checkpoint instead of the seeds, tag
#   $OUT_TAG$SUFFIX, e.g. CKPT=kumo OUT_TAG=kumo_zeroshot). EXTRA_PYTHONPATH (after the snapshot, e.g. /projects/prjs1788/tnp-crop/sdm_pkg:
#   the Kumo package, which the CY-Bench venv does not have). VENV=<python env> (run in that environment instead of the poetry one, through
#   run_europe_venv.sh; e.g. /projects/prjs1788/tnp-crop/venvs/cybench-kumo: the CY-Bench packages + torch 2.14 + Kumo, as sdm needs torch >= 2.7).
#   The horizon is not part of the setting name: use one NAME per horizon.

set -euo pipefail
REPO=${REPO:-/gpfs/home2/vnedungadi/tnp-crop}
BENCH=/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling
ROOT=/projects/prjs1788/tnp-crop
CROP=${CROP:?maize | wheat}
NAME=${NAME:?experiment folder name}
COUNTRIES=${COUNTRIES:-"NL FR DE PL ES IT AT BE BG CZ DK EL HR HU LT RO SE SK"}
SEEDS=${SEEDS:-0 1 2}
SBATCH=${SBATCH:-sbatch}
TIME=${TIME:-12:00:00}
CKPT_EXP=${CKPT_EXP:-exp_8_irrigation_map_tsum}
CKPT_TAG=${CKPT_TAG:-wofost}
OUT_TAG=${OUT_TAG:-$CKPT_TAG}
HORIZON=${HORIZON:-eos}
ORDER_SEED=${ORDER_SEED:-}
SUFFIX=${ORDER_SEED:+_order$ORDER_SEED}
LOGS=$REPO/slurm_logs/$NAME; OUT=$ROOT/cybench_output/$NAME
[ "$SBATCH" = sbatch ] && mkdir -p "$LOGS" "$OUT"
# The benchmark imports nanotabicl from tnp-crop at the start of every country: give the jobs a frozen copy, so that editing the
# repo while they run cannot change them (PYTHONPATH comes before the editable install).
SNAP=$ROOT/code_snapshots/${NAME}_$(date +%Y%m%d_%H%M%S)
[ "$SBATCH" = sbatch ] && mkdir -p "$SNAP" && cp -r "$REPO/nanotabicl" "$SNAP/" && find "$SNAP" -name __pycache__ -prune -exec rm -rf {} +

RUNNER=cybench/runs/tabicl_wofost/run_europe.sh
[ -n "${VENV:-}" ] && RUNNER=$REPO/scripts/slurm/run_europe_venv.sh
jobs=()
run() {  # run <tag> <model> <overrides...>
    local tag=$1 model=$2; shift 2
    j=$(cd "$BENCH" && $SBATCH --parsable ${AFTER:+--dependency=afterok:$AFTER} ${MEM:+--mem=$MEM} --time=$TIME --job-name="$NAME-$tag" --output="$LOGS/cybench_${tag}_%j.out" --error="$LOGS/cybench_${tag}_%j.err" \
        --export="ALL,NAME=$NAME,TAG=$tag,MODEL=$model,CROP=$CROP,COUNTRIES=$COUNTRIES,HORIZON=$HORIZON,TNP_GROUP_ORDER_SEED=$ORDER_SEED,VENV=${VENV:-},PYTHONPATH=$SNAP${EXTRA_PYTHONPATH:+:$EXTRA_PYTHONPATH}" \
        "$RUNNER" "$@")
    echo "$tag: $j"; jobs+=("$j")
}
[ "${SKIP_DEFAULT:-0}" = 1 ] || run tabicl_default_single$SUFFIX tabicl model.n_estimators=1
if [ -n "${CKPT:-}" ]; then
    run ${OUT_TAG}${SUFFIX} tabicl_wofost "model.checkpoint=$CKPT"
elif [ "${SKIP_TRAINED:-0}" != 1 ]; then
    for s in $SEEDS; do
        run ${OUT_TAG}${SUFFIX}_seed$s tabicl_wofost "model.checkpoint=$ROOT/nanotabicl/$CKPT_EXP/${CKPT_TAG}_seed$s/last.pt"
    done
fi
deps=$(IFS=:; echo "${jobs[*]}")
summary=$($SBATCH --parsable --dependency=afterany:$deps --job-name="$NAME-summary" --partition=rome --cpus-per-task=2 --mem=8G --time=00:30:00 \
    --output="$LOGS/summary_%j.out" --error="$LOGS/summary_%j.err" --wrap="
source $BENCH/cybench/runs/tabicl_wofost/env.sh && cd $BENCH && \
poetry run python cybench/runs/tabicl_wofost/summarize_exp.py $OUT > $OUT/summary.txt")
echo "summary job $summary -> $OUT/summary.txt"
