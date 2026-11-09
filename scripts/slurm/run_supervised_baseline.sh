#!/bin/bash
# One supervised baseline x one country, tuned and evaluated the way the CY-Bench benchmark does (cybench/runs/slurm/{screening,walk_forward}.sh), but without the
# predictors WOFOST does not have (EXCLUDE) and without mRMR, so the results are comparable with our models:
#   1. screening: Bayesian (Optuna TPE) search with HP_TRIALS trials (the benchmark's default is 30; the search space is the model's `_search_` block),
#      train -> val, final model on train + val evaluated on the test block; writes optimal_model.yaml;
#   2. walk-forward with that configuration frozen: one fit per forecast year (2017-2021) and per repetition (REPS = 5 seeds, 42..46).
# Models: lightgbm, random_forest (pandas, feature_design features, CPU), lstm_lf, transformer_lf (torch, daily sequences, GPU).
# Submitted per model as an array over the countries by submit_supervised_baselines.sh. Settings (--export): MODEL, NAME, TAG, HP_TRIALS, REPS, EXCLUDE;
# the country is the SLURM_ARRAY_TASK_ID-th of COUNTRY_LIST (default: the 18 European countries; or COUNTRY); CROP (default maize).

#SBATCH --job-name=supervised-baseline
#SBATCH --output=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/supervised-baseline_%A_%a.out
#SBATCH --error=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/supervised-baseline_%A_%a.err

set -euo pipefail
source /home/vnedungadi/AgML-CY-Bench-Modeling/cybench/runs/tabicl_wofost/env.sh
cd "$BENCH_DIR"

COUNTRIES_ALL=(${COUNTRY_LIST:-NL FR DE PL ES IT AT BE BG CZ DK EL HR HU LT RO SE SK})   # default: europe.yaml; COUNTRY_LIST="US SN ZA" for other regions
COUNTRY=${COUNTRY:-${COUNTRIES_ALL[${SLURM_ARRAY_TASK_ID:?COUNTRY or an array task}]}}
MODEL=${MODEL:?lightgbm | random_forest | lstm_lf | transformer_lf}
CROP=${CROP:-maize}; HORIZON=eos
NAME=${NAME:-exp_10_supervised_baselines}
TAG=${TAG:-tuned}
HP_TRIALS=${HP_TRIALS:-30}
REPS=${REPS:-5}
EXCLUDE=${EXCLUDE:-"[vpd,ndvi,drainage_class]"}
RUN=$OUTPUT_ROOT/$NAME/${CROP}_${COUNTRY}_${MODEL}_${HORIZON}_${TAG}
echo "Run $RUN: trials=$HP_TRIALS reps=$REPS exclude=$EXCLUDE ($(date))"

case $MODEL in
    lightgbm|random_forest) FRAME=(dataset.framework=pandas dataset/temporal=feature_design experiment.n_jobs=1 experiment.device=cpu) ;;
    lstm_lf|transformer_lf) FRAME=(dataset.framework=torch experiment.device=cuda experiment.n_jobs=1) ;;
    *) echo "unknown model $MODEL"; exit 1 ;;
esac
COMMON=("dataset/crop=$CROP" "dataset.country=$COUNTRY" dataset.use_cache=false "dataset.temporal.season.end_of_sequence=$HORIZON"
        "dataset.exclude_features=$EXCLUDE" "experiment.name=$NAME" "model=$MODEL" "${FRAME[@]}")

DB=${TMPDIR:-/tmp}/optuna_${SLURM_JOB_ID:-0}_${SLURM_ARRAY_TASK_ID:-0}.db
poetry run python cybench/runs/run_experiments.py "${COMMON[@]}" validation=screening experiment.n_repetitions=1 experiment.seed=42 \
    +hp_search=bayesian "hp_search.n_trials=$HP_TRIALS" "hp_search.storage.url=sqlite:///$DB" "hydra.run.dir=$RUN/screening"
FROZEN=$(dirname "$(ls "$RUN"/screening/*/optimal_model.yaml | head -1)")
poetry run python cybench/runs/run_experiments.py "${COMMON[@]}" validation=walk_forward "validation.frozen_screening_dir=$FROZEN" \
    "experiment.n_repetitions=$REPS" experiment.seed=42 store.model=false "hydra.run.dir=$RUN/walk_forward"
echo "Done: $RUN ($(date))"
