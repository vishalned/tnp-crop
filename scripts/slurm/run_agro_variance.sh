#!/bin/bash
#SBATCH --partition=rome
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --job-name=agro-variance
#SBATCH --output=slurm_logs/agro_prior/variance_%j.out
#SBATCH --error=slurm_logs/agro_prior/variance_%j.err
# Variance structure of the SCM / WOFOST tables vs CY-Bench (experiments/agro_prior/variance_structure.py). Runs in the CY-Bench packages (venvs/cybench-kumo: the poetry env + pyarrow); SCRIPT=variance_structure (default) | prior_coverage
# (its DataFactory builds the CY-Bench features) with tnp-crop and CY-Bench on PYTHONPATH. SCM=<table>, OUT=<dir>.
set -euo pipefail
REPO=${REPO:-/gpfs/home2/vnedungadi/tnp-crop}
BENCH=/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling
source $BENCH/cybench/runs/tabicl_wofost/env.sh
cd $REPO
PYTHONPATH=$REPO:$BENCH /projects/prjs1788/tnp-crop/venvs/cybench-kumo/bin/python -m experiments.agro_prior.${SCRIPT:-variance_structure} \
    --scm ${SCM:-/projects/prjs1788/tnp-crop/scm_agro_v1/scm_maize_daily.parquet} --out ${OUT:-experiments/agro_prior/report}
