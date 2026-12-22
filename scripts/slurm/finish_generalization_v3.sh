#!/bin/bash
# After the exp_23 generalisation evaluations (submit_generalization_eval.sh, exp_23_new_regions / exp_23_wheat): re-summarise both folders,
# collect results, write experiments/agro_prior/exp_23_scm_v3/GENERALIZATION_v3.md, commit and push agro-prior.
#SBATCH --job-name=gen-v3-finish
#SBATCH --output=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/agro_prior/finish_generalization_v3_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/agro_prior/finish_generalization_v3_%j.err
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -uo pipefail
REPO=/gpfs/home2/vnedungadi/tnp-crop; BENCH=/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling; ROOT=/projects/prjs1788/tnp-crop
echo "started $(date)"
sacct -X -n -j "${EVAL_JOBS:-}" -o JobID,JobName%45,State,Elapsed
for n in exp_23_new_regions exp_23_wheat; do  # the per-call summary jobs may have run before the other calls' runs finished
    (source $BENCH/cybench/runs/tabicl_wofost/env.sh && cd $BENCH && poetry run python cybench/runs/tabicl_wofost/summarize_exp.py $ROOT/cybench_output/$n > $ROOT/cybench_output/$n/summary.txt)
    echo "== $n"; cat $ROOT/cybench_output/$n/summary.txt
done
set -e
cd $REPO
uv run python -m analysis.collect_results
uv run python -m experiments.agro_prior.generalization_v3 > experiments/agro_prior/exp_23_scm_v3/GENERALIZATION_v3.md
git add experiments/agro_prior/exp_23_scm_v3/GENERALIZATION_v3.md experiments/agro_prior/generalization_v3.py scripts/slurm/finish_generalization_v3.sh results
git commit -q -m "Agro prior: exp_23 checkpoints on the exp_20 generalisation tasks (maize US SN ZA, EU wheat), GENERALIZATION_v3.md

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git log --oneline -1
git push origin agro-prior || echo "push failed (no network on the compute node?): push from a login node"
echo "finished $(date)"
