#!/bin/bash
# exp_23 wrap-up (runs after the three summary jobs): collect results, build the RESULTS_v3.md tables (data sections; the interpretation is
# written afterwards), commit on agro-prior (no push).
#SBATCH --job-name=exp23-finish
#SBATCH --output=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/agro_prior/finish_exp23_%j.out
#SBATCH --error=/gpfs/home2/vnedungadi/tnp-crop/slurm_logs/agro_prior/finish_exp23_%j.err
#SBATCH --partition=rome
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
set -euo pipefail
cd /gpfs/home2/vnedungadi/tnp-crop
echo "started $(date)"
for e in exp_23_scm_v3_clean exp_23_scm_v3_noise exp_23_wofost_noise; do echo "== $e"; cat /projects/prjs1788/tnp-crop/cybench_output/$e/summary.txt || true; done
uv run python -m analysis.collect_results
uv run python -m experiments.agro_prior.results_v3 > experiments/agro_prior/exp_23_scm_v3/results_tables.md
R=experiments/agro_prior/exp_23_scm_v3/RESULTS_v3.md
{
  echo "# SCM prior v3: pretraining results (exp_23)"
  echo
  echo "> Draft built by scripts/slurm/finish_exp23.sh (job $SLURM_JOB_ID, $(date +%F)): tables only; the interpretation section is still to be written."
  echo
  echo "Runs: 3 seeds each, exp_8 recipe (log-uniform points, official TabICLv2 init), CY-Bench EU maize benchmark. exp_8 clean reused."
  echo "Tables: \`experiments/agro_prior/results_v3.py\` on results/runs.csv. CY-Bench inside the prior's 5-95 % for the median ratio and R²: yes (no flag)."
  echo
  echo "## Results"; echo; cat experiments/agro_prior/exp_23_scm_v3/results_tables.md; echo
  echo "## Coverage of the v3 prior (no training)"; echo; echo "![coverage](coverage/prior_coverage.png)"; echo; cat experiments/agro_prior/exp_23_scm_v3/coverage/prior_coverage.md; echo
  echo "## Distribution gap, v3 table vs CY-Bench (\`nanotabicl.distribution_gap\`; 'WOFOST' in the log = the v3 table)"; echo
  echo "Figures: distribution_gap/. Per comparison: yield mean/sd, median |mean shift| (CY-Bench sd), median shape gap."; echo
  echo '```'; grep "vs CY-Bench" slurm_logs/distribution-gap30793180.out; echo '```'
} > $R
git add configs/experiment/exp_23_*.yaml configs/paths configs/transform/yield_noise.yaml nanotabicl/transforms.py nanotabicl/distribution_gap.py \
    src/data_pipeline/scm/regional_worlds.py src/data_pipeline/scm/prior_scm.py tests/test_regional_worlds.py \
    experiments/agro_prior scripts/slurm/run_agro_scm.sh scripts/slurm/run_agro_variance.sh scripts/slurm/run_distribution_gap.sh \
    scripts/slurm/finish_exp23.sh results analysis/runs.yaml
git commit -q -m "Agro prior v2/v3 regional worlds, YieldNoise transform, coverage checks, exp_23 pretraining (SCM v3 clean/noise, WOFOST noise)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git log --oneline -1
echo "finished $(date)"
