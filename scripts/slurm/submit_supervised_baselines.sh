#!/bin/bash
# The tuned supervised baselines (lightgbm, random_forest, lstm_lf, transformer_lf) on the 18 European maize countries, tuned and evaluated like the CY-Bench
# benchmark but without vpd/ndvi/drainage_class and without mRMR (run on a login node: it only calls sbatch). One array job per model, one task per country
# (run_supervised_baseline.sh), then a summary job (experiments/supervised_baselines/summarize.py).
#
#   bash scripts/slurm/submit_supervised_baselines.sh                         # all four models
#   PILOT=1 bash scripts/slurm/submit_supervised_baselines.sh                 # Croatia only, 2 trials, 2 repetitions -> exp_10_pilot (to check and time)
#   MODELS="lightgbm random_forest" HP_TRIALS=30 REPS=5 bash ...              # a subset / other settings (benchmark defaults: 30 trials, 5 repetitions)
# Environment: MODELS, HP_TRIALS (30), REPS (5), SBATCH ("echo sbatch" = dry run).

set -euo pipefail
REPO=${REPO:-/gpfs/home2/vnedungadi/tnp-crop}
BENCH=/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling
ROOT=/projects/prjs1788/tnp-crop
MODELS=${MODELS:-"lightgbm random_forest lstm_lf transformer_lf"}
SBATCH=${SBATCH:-sbatch}
if [ "${PILOT:-0}" = 1 ]; then NAME=exp_10_pilot; HP_TRIALS=${HP_TRIALS:-2}; REPS=${REPS:-2}; ARRAY=${PILOT_ARRAY:-12-12}; else NAME=exp_10_supervised_baselines; HP_TRIALS=${HP_TRIALS:-30}; REPS=${REPS:-5}; ARRAY=0-17; fi
LOGS=$REPO/slurm_logs/$NAME; OUT=$ROOT/cybench_output/$NAME
[ "$SBATCH" = sbatch ] && mkdir -p "$LOGS" "$OUT"   # array index 12 = HR (COUNTRIES_ALL in run_supervised_baseline.sh)

jobs=()
for model in $MODELS; do
    case $model in
        lightgbm|random_forest) res=(--partition=rome --cpus-per-task=16 --mem=48G --time=24:00:00) ;;
        *) res=(--partition=gpu_a100 --gpus=1 --cpus-per-task=8 --mem=64G --time=48:00:00) ;;
    esac
    j=$($SBATCH --parsable --array=$ARRAY --job-name="$NAME-$model" "${res[@]}" --output="$LOGS/${model}_%A_%a.out" --error="$LOGS/${model}_%A_%a.err" \
        --export="ALL,MODEL=$model,NAME=$NAME,HP_TRIALS=$HP_TRIALS,REPS=$REPS" $REPO/scripts/slurm/run_supervised_baseline.sh)
    echo "$model: array $j (trials $HP_TRIALS, repetitions $REPS)"; jobs+=("$j")
done
deps=$(IFS=:; echo "${jobs[*]}")
summary=$($SBATCH --parsable --dependency=afterany:$deps --job-name="$NAME-summary" --partition=rome --cpus-per-task=2 --mem=8G --time=00:30:00 \
    --output="$LOGS/summary_%j.out" --error="$LOGS/summary_%j.err" --wrap="
source $BENCH/cybench/runs/tabicl_wofost/env.sh && cd $BENCH && \
poetry run python $REPO/experiments/supervised_baselines/summarize.py $OUT > $OUT/summary.txt")
echo "summary job $summary -> $OUT/summary.txt"
