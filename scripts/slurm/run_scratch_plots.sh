#!/bin/bash
# After the exp_14 runs: collect the results into results/runs.csv and write experiments/scratch_pretrain/results_table.csv and figures/summary.png (CPU job, light).
#SBATCH --job-name=exp14-plots
#SBATCH --output=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/exp_14_scratch/plots_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/exp_14_scratch/plots_%j.err
#SBATCH --partition=rome
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
cd /gpfs/home2/vnedungadi/tnp-crop
rm -rf /projects/prjs1788/tnp-crop/nanotabicl/exp_14_smoke    # the smoke runs must not end up in the results
uv run python -m analysis.collect_results
uv run python -m experiments.scratch_pretrain.make_table
uv run python -m experiments.scratch_pretrain.make_summary_figure
