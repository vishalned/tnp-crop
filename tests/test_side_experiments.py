"""Tests for the side experiments' plug-ins (exp_16-exp_19): group-wise column order, horizon mix, self-supervised targets, the
multi-target model."""

import numpy as np
import pytest

from nanotabicl.column_order import column_group, group_order, group_permutation
from nanotabicl.crop_tables import CropTableConfig, CropTables
from nanotabicl.sources import HorizonMixStream, with_horizon
from tests.test_nanotabicl import calendar_table


@pytest.fixture(scope="module")
def table_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("table") / "wofost_maize_daily.parquet"
    calendar_table(["France"] * 12 + ["Germany"] * 11).to_parquet(path, index=False)
    return str(path)


@pytest.fixture(scope="module")
def tables(table_path):
    return CropTables(table_path, CropTableConfig(min_context_years=3, max_context_years=6))


# ----- exp_16: modality order


def test_group_permutation_moves_whole_groups_and_keeps_their_inner_order(tables):
    names = tables.feature_names
    for seed in (1, 2, 3):
        perm = group_permutation(names, seed)
        assert sorted(perm.tolist()) == list(range(len(names)))
        new = [names[j] for j in perm]
        for g in group_order(names):  # each group's columns are contiguous and in their original order
            pos = [i for i, n in enumerate(new) if column_group(n) == g]
            assert pos == list(range(pos[0], pos[0] + len(pos)))
            assert [new[i] for i in pos] == [n for n in names if column_group(n) == g]
    assert group_order([names[j] for j in group_permutation(names, 1)]) != group_order(names)


# ----- exp_19: horizon mix


def test_other_horizon_shares_the_rows_and_only_changes_the_features(tables):
    mid = with_horizon(tables, "middle-of-season")
    assert mid.config.horizon == "middle-of-season" and tables.config.horizon == "eos"
    assert mid.df is tables.df and mid.y is tables.y
    assert mid.features.shape[0] == tables.features.shape[0]
    assert mid.features.shape[1] < tables.features.shape[1]  # fewer 30-day blocks before mid-season
    assert tables.features.shape[1] == len(tables.feature_names)  # the original is untouched


def test_horizon_mix_stream_draws_both_horizons(tables):
    mid = with_horizon(tables, "middle-of-season")
    stream = iter(HorizonMixStream([tables, mid], 0.5, 2, seed=0))
    counts = {next(stream)["x"].shape[-1] for _ in range(30)}
    assert counts == {tables.features.shape[1], mid.features.shape[1]}
    only_eos = iter(HorizonMixStream([tables, mid], 0.0, 2, seed=0))
    assert {next(only_eos)["x"].shape[-1] for _ in range(10)} == {tables.features.shape[1]}


# ----- exp_18: self-supervised targets and the multi-target model


def _bound(transform, tables):
    transform.bind(tables)
    return transform


def test_ssl_target_hides_the_whole_variable_and_its_twin(tables):
    from nanotabicl.transforms import SelfSupervisedTarget

    t = _bound(SelfSupervisedTarget(), tables)
    names = tables.feature_names
    for seed in range(10):
        rng = np.random.default_rng(seed)
        batch = tables.sample_batch(rng, 3)
        x_full = batch["x"].numpy().copy()
        out = t(batch, None, np.random.default_rng(seed))
        assert out["x"].shape[:2] == out["y"].shape and out["x"].shape[0] == 3
        y = out["y"].numpy()
        target = [j for j in range(len(names)) if np.array_equal(x_full[:, :, j], y)]
        assert target, "y is one of the input columns"
        group = column_group(names[target[0]])
        hidden = set(t.hidden(group).tolist())
        assert out["x"].shape[-1] == len(names) - len(hidden)
        kept = [n for j, n in enumerate(names) if j not in hidden]
        assert all(column_group(n) != group for n in kept)
        twin = group[4:] if group.startswith("cum_") else f"cum_{group}"
        assert all(column_group(n) != twin for n in kept)


def test_ssl_multitarget_labels_and_masks(tables):
    from nanotabicl.transforms import SelfSupervisedMultiTarget

    t = _bound(SelfSupervisedMultiTarget(slots=9), tables)
    shapes = set()
    for seed in range(20):
        batch = tables.sample_batch(np.random.default_rng(seed), 2)
        out = t(batch, None, np.random.default_rng(seed))
        y = out["y"].numpy()
        assert y.shape == (*out["x"].shape[:2], 9)
        present = ~np.isnan(y)
        assert present.any(axis=-1).all()  # at least one target per table
        assert (present == present[:1, :1]).all()  # the same targets for every row and table of the batch
        shapes.add(int(present[0, 0].sum()))
    assert len(shapes) > 1  # sometimes all time steps, sometimes a subset


def test_multitarget_model_shapes_and_single_label_is_slot_zero():
    import torch

    from nanotabicl import checkpoint
    from nanotabicl.train import pinball_loss

    model, config = checkpoint.build_model("scratch", "tiny", target_slots=4)
    assert type(model).__name__ == "MultiTargetNanoTabICL" and config["target_slots"] == 4
    x, y = torch.randn(2, 12, 7), torch.randn(2, 8, 4)
    y[..., 2:] = float("nan")
    out = model(x, y)
    assert out.shape == (2, 4, 4, 19)
    single = model(x, y[..., 0])
    as_slot0 = model(x, torch.cat([y[..., :1], torch.full_like(y[..., 1:], float("nan"))], -1))[:, :, 0]
    assert single.shape == (2, 4, 19) and torch.allclose(single, as_slot0)
    # the masked loss over present slots = the ordinary loss on those slots
    target = torch.randn(2, 4, 4)
    target[..., 1:] = float("nan")
    assert torch.allclose(pinball_loss(out, target), pinball_loss(out[:, :, 0], target[..., 0]))


def test_multitarget_checkpoint_round_trip(tmp_path):
    import torch

    from nanotabicl import checkpoint

    model, config = checkpoint.build_model("scratch", "tiny", target_slots=3)
    checkpoint.save(str(tmp_path / "m.pt"), model, config)
    again, _ = checkpoint.build_model(str(tmp_path / "m.pt"))
    x, y = torch.randn(1, 10, 5), torch.randn(1, 6)
    assert torch.equal(model(x, y), again(x, y))


# ----- exp_17: Kumo Tabular adapter


def test_kumo_preprocessing_equals_the_recipe_processors():
    sdm = pytest.importorskip("sdm")
    import torch

    import sdm.processing as sp
    from nanotabicl.kumo import preprocess

    torch.manual_seed(0)
    x = torch.randn(1, 60, 6, dtype=torch.float64) * torch.tensor([1, 10, 0.1, 5, 1, 1], dtype=torch.float64)
    x[0, 50, 1] = 500.0  # an outlier in a query row, and one in a context row
    x[0, 3, 3] = -80.0
    n_train = 40
    steps = sp.Sequential(sp.Cast(torch.float64), sp.Standardize(eps=1e-6), sp.Clip(-100.0, 100.0), sp.ClipSigma(threshold=4.0, method="log"))
    table = sdm.TableTensor.from_tensor(x[0])
    steps.fit(sdm.TableTensor.from_tensor(x[0, :n_train]))
    expected = steps.transform(table).numerical.float()
    assert torch.allclose(preprocess(x.float(), n_train)[0], expected, atol=1e-5)


def test_kumo_adapter_shapes_and_checkpoint_round_trip(tmp_path):
    pytest.importorskip("sdm")
    import os

    import torch

    from nanotabicl import checkpoint

    if not os.path.isdir(os.environ.get("HF_HOME", "/projects/prjs1788/tnp-crop/hf_cache")):
        pytest.skip("no Kumo weights cache")
    os.environ.setdefault("HF_HOME", "/projects/prjs1788/tnp-crop/hf_cache")
    model, config = checkpoint.build_model("kumo", "small")
    assert 28.0 < sum(p.numel() for p in model.parameters()) / 1e6 < 29.0
    x, y = torch.randn(2, 30, 8), torch.randn(2, 20)
    with torch.no_grad():
        out = model(x, y)
    assert out.shape == (2, 10, 999) and torch.isfinite(out).all()
    checkpoint.save(str(tmp_path / "k.pt"), model, config)
    again, _ = checkpoint.build_model(str(tmp_path / "k.pt"))
    with torch.no_grad():
        assert torch.allclose(again(x, y), out)


def test_multitarget_mini_has_about_the_parameters_of_the_mini_model():
    from nanotabicl import checkpoint

    single, _ = checkpoint.build_model("scratch", "mini")
    multi, _ = checkpoint.build_model("scratch", "mini", target_slots=9)
    n_single, n_multi = (sum(p.numel() for p in m.parameters()) for m in (single, multi))
    assert n_single < n_multi < 1.01 * n_single
