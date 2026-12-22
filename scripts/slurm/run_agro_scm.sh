#!/bin/bash
# Agronomic SCM prior (experiments/agro_prior/SPEC.md). One CPU job, steps chosen with STEP (via --export):
#   STEP=inputs  pack the ERA5-Land weather caches into one array + derive the 5-layer soils   -> $INPUTS
#   STEP=smoke   300 random locations: the main run (3 jitters) + spin-up fill 0 / 1 (1 jitter), smoke_check vs WOFOST
#   STEP=full    every location: $OUT/scm_maize_daily.parquet (GEN_ARGS: e.g. "--replicates 3 --jitters 1")
#   STEP=v2      regional worlds (src/data_pipeline/scm/regional_worlds.py) -> $OUT (GEN_ARGS: e.g. "--worlds-per-country 80
#                --max-sites 60 --workers 16"; give the job as many CPUs, sbatch --cpus-per-task=16)
# Default paths: INPUTS=/projects/prjs1788/tnp-crop/scm_inputs, OUT=/projects/prjs1788/tnp-crop/scm_agro_v1

#SBATCH --job-name=agro-scm
#SBATCH --output=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/agro-scm_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/agro-scm_%j.err
#SBATCH --partition=rome
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=06:00:00

set -euo pipefail
echo "Job started at: $(date), STEP=${STEP:?set STEP}"
start_ts=$(date +%s)
cd /gpfs/home2/vnedungadi/tnp-crop
PROJ=/projects/prjs1788/tnp-crop
INPUTS=${INPUTS:-$PROJ/scm_inputs}
OUT=${OUT:-$PROJ/scm_agro_v1}
LOCATIONS=${LOCATIONS:-data/raw/locations/locations_maize_eu27_dense700_s42.csv}
RAW_SOIL=${RAW_SOIL:-$PROJ/data/raw/soilgrids_raw/soilgrids_raw_maize_eu27_dense700_s42.parquet}
WOFOST=${WOFOST:-$PROJ/wofost_eu_grid_dense_omfix/processed/wofost_maize_daily.parquet}
export UV_CACHE_DIR=$PROJ/uv-cache

case "$STEP" in
  inputs)
    uv run python -m src.data_pipeline.scm.inputs --locations-csv "$LOCATIONS" --raw-soil "$RAW_SOIL" --out-dir "$INPUTS"
    ;;
  smoke)
    SMOKE=$PROJ/scm_agro_smoke
    COMMON="--inputs-dir $INPUTS --locations-csv $LOCATIONS --max-locations 300 --seed 0"
    uv run python -m src.data_pipeline.scm.prior_scm $COMMON --out-dir $SMOKE/main
    uv run python -m src.data_pipeline.scm.prior_scm $COMMON --jitters 1 --spinup-fill 0.0 --out-dir $SMOKE/fill0
    uv run python -m src.data_pipeline.scm.prior_scm $COMMON --jitters 1 --spinup-fill 1.0 --out-dir $SMOKE/fill1
    uv run python -m experiments.agro_prior.smoke_check --scm $SMOKE/main/scm_maize_daily.parquet \
        --fill0 $SMOKE/fill0/scm_maize_daily.parquet --fill1 $SMOKE/fill1/scm_maize_daily.parquet \
        --wofost "$WOFOST" --out experiments/agro_prior/smoke
    ;;
  full)
    uv run python -m src.data_pipeline.scm.prior_scm --inputs-dir "$INPUTS" --locations-csv "$LOCATIONS" --out-dir "$OUT" ${GEN_ARGS:-}
    ;;
  v2)
    uv run python -m src.data_pipeline.scm.regional_worlds --inputs-dir "$INPUTS" --locations-csv "$LOCATIONS" --out-dir "$OUT" ${GEN_ARGS:-}
    ;;
  *) echo "unknown STEP $STEP"; exit 1 ;;
esac

elapsed=$(( $(date +%s) - start_ts ))
echo "Job finished at: $(date), runtime ${elapsed} s (~$((elapsed/60)) min)"
