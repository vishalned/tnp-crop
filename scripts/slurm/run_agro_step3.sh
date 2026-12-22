#!/bin/bash
#SBATCH --partition=rome
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --job-name=agro-step3
#SBATCH --output=slurm_logs/agro_prior/step3_%j.out
#SBATCH --error=slurm_logs/agro_prior/step3_%j.err
# Step 3 analyses of the agronomic SCM (experiments/agro_prior/step3.py): STEP=coverage|variability, SCM=<table>.
set -euo pipefail
cd ${REPO:-/gpfs/home2/vnedungadi/tnp-crop}
uv run python -m experiments.agro_prior.step3 "$STEP" --scm "$SCM" --out ${OUT:-experiments/agro_prior/report}
