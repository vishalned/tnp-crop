#!/bin/bash
# Generalisation test, inference only (no pretraining; run on a login node: it only calls sbatch): default TabICL (single pass) and our final model (exp_8: log-uniform +
# TSUM + irrigation map, seeds 0-2, single pass) on other regions or another crop, CY-Bench walk-forward without vpd/ndvi/drainage_class, no HPO, no mRMR (like the main
# comparison). One GPU job per setting over COUNTRIES (run_europe.sh), then a summary job.
#
#   CROP=maize COUNTRIES="US SN ZA" NAME=exp_11_new_regions bash scripts/slurm/submit_generalization_eval.sh
#   CROP=wheat NAME=exp_12_wheat bash scripts/slurm/submit_generalization_eval.sh        # the 18 European countries (needs yield_quality_wheat_* files)
# Environment: CROP, COUNTRIES (default: the 18 European countries), NAME, SEEDS ("0 1 2"), TIME (12:00:00), SBATCH ("echo sbatch" = dry run).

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
LOGS=$REPO/slurm_logs/$NAME; OUT=$ROOT/cybench_output/$NAME
[ "$SBATCH" = sbatch ] && mkdir -p "$LOGS" "$OUT"

jobs=()
run() {  # run <tag> <model> <overrides...>
    local tag=$1 model=$2; shift 2
    j=$(cd "$BENCH" && $SBATCH --parsable --time=$TIME --job-name="$NAME-$tag" --output="$LOGS/cybench_${tag}_%j.out" --error="$LOGS/cybench_${tag}_%j.err" \
        --export="ALL,NAME=$NAME,TAG=$tag,MODEL=$model,CROP=$CROP,COUNTRIES=$COUNTRIES" cybench/runs/tabicl_wofost/run_europe.sh "$@")
    echo "$tag: $j"; jobs+=("$j")
}
run tabicl_default_single tabicl model.n_estimators=1
for s in $SEEDS; do
    run wofost_seed$s tabicl_wofost "model.checkpoint=$ROOT/nanotabicl/exp_8_irrigation_map_tsum/wofost_seed$s/last.pt"
done
deps=$(IFS=:; echo "${jobs[*]}")
summary=$($SBATCH --parsable --dependency=afterany:$deps --job-name="$NAME-summary" --partition=rome --cpus-per-task=2 --mem=8G --time=00:30:00 \
    --output="$LOGS/summary_%j.out" --error="$LOGS/summary_%j.err" --wrap="
source $BENCH/cybench/runs/tabicl_wofost/env.sh && cd $BENCH && \
poetry run python cybench/runs/tabicl_wofost/summarize_exp.py $OUT > $OUT/summary.txt")
echo "summary job $summary -> $OUT/summary.txt"
