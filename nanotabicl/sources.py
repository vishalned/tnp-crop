"""Where a training step's batch comes from: crop tables, prior tables (the TabICLv2 prior), or a mix.

`prior_fraction` (config group `source`) is the share of steps with a prior batch: 0 = crop only (the default), 1 = prior only, in between = a mix.
Prior batches have random shapes (`prior_shapes: random`, TabICL-style) or the shapes of the crop sampler's batches (`prior_shapes: matched`: the
control for crop training, and the SCM half of the 50 % mix). The matched shapes are drawn with the training seed plus `shape_seed_offset`
(0: the crop run's own batches, step by step; 10000: fresh draws of the same sampler).

`mix_horizons` (off by default, e.g. `[middle-of-season]`, config `horizon_mix`): crop batches whose features are cut at another horizon in
`horizon_fraction` of the steps (one horizon per batch; the rows are the same, only the features differ), the rest at `data.horizon`.
"""

import copy
import dataclasses

import numpy as np
from torch.utils.data import DataLoader, IterableDataset


class CropStream(IterableDataset):
    """Endless stream of crop batches (seeded)."""

    def __init__(self, tables, batch_size: int, seed: int):
        super().__init__()
        self.tables, self.batch_size, self.seed = tables, batch_size, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            yield self.tables.sample_batch(rng, self.batch_size)


def with_horizon(tables, horizon: str):
    """The same crop tables with the features cut at another horizon: shares the rows (df, y, points, years) and the sampler, and only
    rebuilds the feature matrix, its normaliser and its own copies of the transforms."""
    other = copy.copy(tables)
    other.config = dataclasses.replace(tables.config, horizon=horizon)
    other.features, other.feature_names = other._features(tables.df)
    other.transforms = copy.deepcopy(tables.transforms)
    for transform in other.transforms:
        transform.bind(other)
    return other


class HorizonMixStream(IterableDataset):
    """Endless stream of crop batches (seeded): each batch comes from `tables[0]` (the run's horizon), or with probability `fraction` from one
    of the other horizons' tables (chosen uniformly)."""

    def __init__(self, tables: list, fraction: float, batch_size: int, seed: int):
        super().__init__()
        self.tables, self.fraction, self.batch_size, self.seed = tables, fraction, batch_size, seed

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        while True:
            k = 1 + int(rng.integers(len(self.tables) - 1)) if rng.random() < self.fraction else 0
            yield self.tables[k].sample_batch(rng, self.batch_size)


def choose_source(rng: np.random.Generator, prior_fraction: float) -> str:
    """"prior" or "crop" for one step. The coin is only flipped for a real mix, so a pure crop or prior run draws nothing."""
    if prior_fraction >= 1:
        return "prior"
    if prior_fraction <= 0:
        return "crop"
    return "prior" if rng.random() < prior_fraction else "crop"


def build_streams(cfg, crop, n_steps: int) -> dict:
    """{"crop": iterator, "prior": iterator} of batches for the sources the run uses. `cfg` is the Hydra config (source, recipe, seed)."""
    src, rec, seed = cfg.source, cfg.recipe, cfg.seed
    streams = {}
    if src.prior_fraction < 1:
        if crop is None:
            raise ValueError("this run needs data.table (crop tables) for its crop batches.")
        horizons = list(src.get("mix_horizons") or [])
        if horizons:
            tables = [crop] + [with_horizon(crop, h) for h in horizons]
            print("horizon mix: " + ", ".join(f"{t.config.horizon} ({t.features.shape[1]} features)" for t in tables)
                  + f"; other horizons in {src.horizon_fraction:.0%} of the crop steps")
            stream = HorizonMixStream(tables, src.horizon_fraction, rec.batch_size, seed)
        else:
            stream = CropStream(crop, rec.batch_size, seed)
        streams["crop"] = iter(DataLoader(stream, batch_size=None))
    if src.prior_fraction > 0:
        if src.prior_shapes == "matched":
            from nanotabicl.prior_tables import MatchedPriorTables, crop_batch_shapes

            shapes = crop_batch_shapes(crop, rec.batch_size, n_steps, seed + src.shape_seed_offset)
            print(f"prior tables with the crop batches' shapes: rows {min(s[0] for s in shapes)}-{max(s[0] for s in shapes)}, "
                  f"features {sorted(set(s[1] for s in shapes))}")
            streams["prior"] = iter(DataLoader(MatchedPriorTables(shapes, rec.batch_size, seed), batch_size=None,
                                               num_workers=src.num_workers))
        else:
            from nanotabicl.prior_tables import PriorTables

            ds = PriorTables(rec.batch_size, max_rows=src.prior_max_rows, max_features=src.prior_max_features, seed=seed)
            streams["prior"] = iter(DataLoader(ds, batch_size=None, num_workers=src.num_workers, persistent_workers=src.num_workers > 0))
    return streams
