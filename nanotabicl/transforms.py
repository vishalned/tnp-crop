"""Transforms of a sampled training batch (Hydra config group `transform`, collected under `transforms`).

A transform is called as `transform(batch, idx, rng)` right after `CropTables.sample_batch` has built the batch
{"x": [B, rows, features], "y": [B, rows], "n_train"} (idx = [B, rows] row indices of the tables) and returns the batch. `bind(tables)` is
called once by `CropTables` with the table object, for transforms that need its data. The transforms run in the order of the config.
"""

import numpy as np
import torch


class PermuteYields:
    """Sanity test: shuffle the yields among all rows (context and query) of every table: no feature -> yield signal is left."""

    def bind(self, tables) -> None:
        pass

    def __call__(self, batch: dict, idx: np.ndarray, rng: np.random.Generator) -> dict:
        y = batch["y"].numpy()
        batch["y"] = torch.from_numpy(np.stack([row[rng.permutation(len(row))] for row in y]))
        return batch


class ObservationNoise:
    """Observational noise on fPAR, ssm and rsm (nanotabicl/obs_noise.py): sigma (and for fPAR a background offset bg) once per table, the noise
    per value on the daily series, the CY-Bench features recomputed. The draws are returned as batch["noise_params"] for the training log."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.noise = None

    def bind(self, tables) -> None:
        from nanotabicl.obs_noise import ObservationNoise as Noise

        self.noise = Noise(tables.df, tables.feature_names, tables.normalizer, horizon=tables.config.horizon, seed=self.seed)

    def __call__(self, batch: dict, idx: np.ndarray, rng: np.random.Generator) -> dict:
        x = batch["x"].numpy()  # a copy made by the sampler: written in place
        params = np.stack([self.noise.draw() for _ in range(len(idx))])
        for b in range(len(idx)):
            for col, values in self.noise.apply(idx[b], params[b]).items():
                x[b, :, col] = values
        batch["noise_params"] = torch.from_numpy(params)
        return batch


def yield_noise(y: np.ndarray, rng: np.random.Generator, lam_range=(0.02, 2.0), p_clean: float = 0.25) -> tuple:
    """One table's yields with independent noise per row: with probability p_clean none, else sigma = lam * sd(y), lam ~
    logU(lam_range). Returns (noisy y, lam; lam = 0 for a noise-free table). Shared by YieldNoise and the prior checks."""
    if rng.random() < p_clean:
        return y, 0.0
    lam = float(np.exp(rng.uniform(np.log(lam_range[0]), np.log(lam_range[1]))))
    return y + rng.normal(0.0, lam * float(np.std(y)), size=y.shape).astype(y.dtype), lam


class YieldNoise:
    """Independent noise on the yields of every training table (context and query rows): with probability p_clean a table is
    noise-free, else sigma = lam * sd(y in the table), lam ~ logU(lam_range) per table (any signal-to-noise level; works on SCM and
    WOFOST tables alike). The draws are returned as batch["yield_noise_lam"] [B]."""

    def __init__(self, lam_range=(0.02, 2.0), p_clean: float = 0.25):
        self.lam_range, self.p_clean = tuple(lam_range), p_clean

    def bind(self, tables) -> None:
        pass

    def __call__(self, batch: dict, idx: np.ndarray, rng: np.random.Generator) -> dict:
        y = batch["y"].numpy()  # a copy made by the sampler
        lams = np.zeros(len(y))
        for b in range(len(y)):
            y[b], lams[b] = yield_noise(y[b], rng, self.lam_range, self.p_clean)
        batch["y"] = torch.from_numpy(y)
        batch["yield_noise_lam"] = torch.from_numpy(lams)
        return batch


class _HiddenVariable:
    """Self-supervised targets (exp_18): per batch, hide one dynamic variable from the inputs and make (some of) its columns the target. The
    variable's cumulative twin (`prec` <-> `cum_prec`, ...) is hidden as well, or the target could be read from it. Yields are not used."""

    def __init__(self, min_std: float = 1e-3, max_tries: int = 20):
        self.min_std, self.max_tries = min_std, max_tries

    def bind(self, tables) -> None:
        from nanotabicl.column_order import column_group

        names = tables.feature_names
        groups = {}
        for j, n in enumerate(names):
            groups.setdefault(column_group(n), []).append(j)
        groups.pop("static", None)
        self.groups = {g: np.array(c) for g, c in groups.items()}
        self.n_features = len(names)

    def hidden(self, group: str) -> np.ndarray:
        twin = group[4:] if group.startswith("cum_") else f"cum_{group}"
        return np.concatenate([self.groups[group]] + ([self.groups[twin]] if twin in self.groups else []))

    def usable(self, x: np.ndarray, cols: np.ndarray, n_train: int) -> np.ndarray:
        """The columns among `cols` that vary over the context rows of every table (else the target is constant)."""
        return cols[(x[:, :n_train, cols].std(axis=1) > self.min_std).all(axis=0)]

    def pick(self, x: np.ndarray, n_train: int, rng: np.random.Generator) -> tuple:
        names = sorted(self.groups)
        for _ in range(self.max_tries):
            group = names[rng.integers(len(names))]
            cols = self.usable(x, self.groups[group], n_train)
            if len(cols):
                keep = np.setdiff1d(np.arange(self.n_features), self.hidden(group))
                return group, cols, keep
        raise RuntimeError("no variable with a non-constant column in this batch")


class SelfSupervisedTarget(_HiddenVariable):
    """y = one column (one time step of one statistic) of a random dynamic variable; that variable and its twin are removed from x."""

    def __call__(self, batch: dict, idx: np.ndarray, rng: np.random.Generator) -> dict:
        x = batch["x"].numpy()
        _, cols, keep = self.pick(x, batch["n_train"], rng)
        target = cols[rng.integers(len(cols))]
        batch["y"] = torch.from_numpy(np.ascontiguousarray(x[:, :, target]))
        batch["x"] = torch.from_numpy(np.ascontiguousarray(x[:, :, keep]))
        return batch


class SelfSupervisedMultiTarget(_HiddenVariable):
    """y = all columns of a random dynamic variable, as [B, rows, slots] (NaN-padded to `slots`, for the multi-target model,
    nanotabicl/multitarget.py); that variable and its twin are removed from x. Each table keeps a random subset of the targets (at least one,
    the others NaN), so that a single target, as yield at evaluation (slot 0), is a case the model has seen."""

    def __init__(self, slots: int = 9, keep_all_fraction: float = 0.5, min_std: float = 1e-3, max_tries: int = 20):
        super().__init__(min_std, max_tries)
        self.slots, self.keep_all_fraction = slots, keep_all_fraction

    def __call__(self, batch: dict, idx: np.ndarray, rng: np.random.Generator) -> dict:
        x = batch["x"].numpy()
        _, cols, keep = self.pick(x, batch["n_train"], rng)
        cols = cols[:self.slots]
        y = np.full((*x.shape[:2], self.slots), np.nan, dtype=x.dtype)
        y[..., :len(cols)] = x[:, :, cols]
        if rng.random() >= self.keep_all_fraction:  # a random subset of the targets, at least one
            drop = rng.random(len(cols)) < rng.random()
            drop[rng.integers(len(cols))] = False
            y[..., np.flatnonzero(drop)] = np.nan
            if rng.random() < 0.5:  # and sometimes the kept target(s) moved to the front, like yield in slot 0
                kept = np.flatnonzero(~np.isnan(y[0, 0]))
                y = np.concatenate([y[..., kept], np.full((*x.shape[:2], self.slots - len(kept)), np.nan, dtype=x.dtype)], -1)
        batch["y"] = torch.from_numpy(y)
        batch["x"] = torch.from_numpy(np.ascontiguousarray(x[:, :, keep]))
        return batch
