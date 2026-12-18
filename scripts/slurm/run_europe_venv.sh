#!/bin/bash
#SBATCH --job-name=cybench-europe-venv
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
# CY-Bench's run_europe.sh (unchanged; same arguments and environment) in another Python environment $VENV instead of the poetry one:
# an exported bash function `poetry` turns `poetry run python ...` into $VENV's python (functions come before PATH, also in the child
# `bash run_tabicl_wofost.sh`). The CY-Bench repo goes on PYTHONPATH (in the poetry env it is an editable install).
# Used for Kumo Tabular (exp_17), whose package needs torch >= 2.7; the poetry env has torch 2.6. Set by submit_generalization_eval.sh (VENV=...).
set -uo pipefail
VENV=${VENV:?python environment}
BENCH=/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling
export PYTHONPATH=${PYTHONPATH:+$PYTHONPATH:}$BENCH
poetry() {
    [ "$1" = run ] || { echo "run_europe_venv.sh: only 'poetry run' is supported, got: $*" >&2; return 2; }
    shift; PATH="$VENV/bin:$PATH" "$@"
}
export -f poetry
echo "python: $VENV/bin/python ($("$VENV/bin/python" -c 'import torch; print("torch", torch.__version__)'))"
exec bash "$BENCH/cybench/runs/tabicl_wofost/run_europe.sh" "$@"
