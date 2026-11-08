#!/bin/bash
# TabICL's 8-view test-time ensemble (n_estimators=8) for the paper's three models, inference only (no training; run on a login node: it only calls sbatch):
# default TabICL (official weights), the SCM control (exp_2c, seeds 0-2) and the final model (exp_8: log-uniform + TSUM + irrigation map, seeds 0-2).
# Each is the CY-Bench benchmark on the 18 European maize countries (screening + walk-forward, no HPO, no mRMR, REPS=1: the ensemble's views are seeded).
#
#   bash scripts/slurm/submit_ensemble_eval.sh        # 7 GPU jobs + a summary job; results in cybench_output/exp_9_ensemble8/
#
# Then: uv run python -m analysis.collect_results; uv run python -m analysis.make_plots ensemble8. Environment: SEEDS (default "0 1 2"), SBATCH ("echo sbatch" = dry run),
# TIME (default 12:00:00).

set -euo pipefail
REPO=${REPO:-/gpfs/home2/vnedungadi/tnp-crop}
BENCH=/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling
ROOT=/projects/prjs1788/tnp-crop
EXP=exp_9_ensemble8
SEEDS=${SEEDS:-0 1 2}
SBATCH=${SBATCH:-sbatch}
TIME=${TIME:-12:00:00}
LOGS=$REPO/slurm_logs/$EXP; BENCH_ROOT=$ROOT/cybench_output/$EXP
[ "$SBATCH" = sbatch ] && mkdir -p "$LOGS" "$BENCH_ROOT"

jobs=()
run() {  # run <tag> <model> <extra overrides...>
    local tag=$1 model=$2; shift 2
    j=$(cd "$BENCH" && $SBATCH --parsable --time=$TIME --job-name="$EXP-$tag" --output="$LOGS/cybench_${tag}_%j.out" --error="$LOGS/cybench_${tag}_%j.err" \
        --export="ALL,NAME=$EXP,TAG=$tag,MODEL=$model" cybench/runs/tabicl_wofost/run_europe.sh "$@" model.n_estimators=8)
    echo "$tag: $j"; jobs+=("$j")
}
run tabicl_default_ens8 tabicl
for s in $SEEDS; do
    run scm_seed$s tabicl_wofost "model.checkpoint=$ROOT/nanotabicl/exp_2c_scm_control_loguniform/scm_seed$s/last.pt"
    run wofost_seed$s tabicl_wofost "model.checkpoint=$ROOT/nanotabicl/exp_8_irrigation_map_tsum/wofost_seed$s/last.pt"
done

deps=$(IFS=:; echo "${jobs[*]}")
summary=$($SBATCH --parsable --dependency=afterany:$deps --job-name="$EXP-summary" --partition=rome --cpus-per-task=2 --mem=8G --time=00:30:00 \
    --output="$LOGS/summary_%j.out" --error="$LOGS/summary_%j.err" --wrap="
source $BENCH/cybench/runs/tabicl_wofost/env.sh && cd $BENCH && \
poetry run python cybench/runs/tabicl_wofost/summarize_exp.py $BENCH_ROOT > $BENCH_ROOT/summary.txt")
echo "summary job $summary -> $BENCH_ROOT/summary.txt"
