"""Figures of the from-scratch pretraining test (exp_14): the paper_figures_v2 drawing code with this folder's config.yaml and output folder.

    uv run python -m experiments.scratch_pretrain.make_figures [name ...]
"""

import copy
import os
import sys

import pandas as pd
import yaml

from experiments.paper_figures_v2 import make_figures as v2

HERE = os.path.dirname(os.path.abspath(__file__))


def main(only=()):
    cfg = yaml.safe_load(open(f"{HERE}/config.yaml"))
    runs = pd.read_csv(f"{v2.ROOT}/results/runs.csv")
    for name, fc in cfg["figures"].items():
        if only and name not in only:
            continue
        print(name)
        v2.KINDS[fc["kind"]](copy.deepcopy(cfg), runs, name, copy.deepcopy(fc))


if __name__ == "__main__":
    main(sys.argv[1:])
