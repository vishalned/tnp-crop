#!/bin/bash
# Statistical tests for rq1a (paired year-block bootstrap, country bootstrap, Wilcoxon signed-rank) and their figures/tables; reads the saved walk-forward
# predictions only (CPU, a few minutes). Output: experiments/paper_figures_v2/figures/stats_rq1a*.{png,pdf,csv,md,tex}
#   sbatch scripts/slurm/run_stats_rq1a.sh                (B = 10000 replicates)
#   sbatch --export=ALL,B=200 scripts/slurm/run_stats_rq1a.sh   (quick test)

#SBATCH --job-name=stats-rq1a
#SBATCH --output=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/stats-rq1a%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/stats-rq1a%j.err
#SBATCH --mem=16G
#SBATCH --partition=rome
#SBATCH --time=01:00:00

set -euo pipefail
echo "Job started at:  $(date)"
cd ${REPO:-/home/vnedungadi/tnp-crop}
uv run python -u -m experiments.paper_figures_v2.stats_rq1a --b ${B:-10000} --seed ${SEED:-0}
echo "Job finished at:  $(date)"
