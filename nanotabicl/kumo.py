"""NVIDIA Kumo Tabular (regression) behind NanoTabICLv2's interface, for continued pretraining and evaluation (exp_17).

`KumoTabular` (package `structured-data-models`, extra `kumo`; weights `nvidia/Kumo-Tabular`, revision v1.0.1) is an in-context tabular model
like TabICLv2 (column / row encoder, then an ICL transformer; 999 output quantiles). Its torch module `_KumoTabular.forward(x [B, R, C],
y_context [B, R_train], categorical_mask [B, C])` returns [B, R_test, 999] quantiles, but unlike NanoTabICLv2 it expects features already
preprocessed by its recipe (`sdm/models/kumo/tabular/recipe.py`). `KumoAdapter.forward(x, y_train)` does the recipe's deterministic part per
table, fitted on the context rows, then calls the module:

    standardize (population std + 1e-6) -> clip to [-100, 100] -> ClipSigma(threshold=4, method="log")

The recipe's random parts (one of four numeric transforms, random sign flips, a column shuffle, choosing 500 columns) only diversify its
ensemble members; left out, as for the single-pass TabICL models (one pass, fixed column order). Constant columns stay in (as zeros) instead of
being dropped, so that all tables of a batch keep their shape. The target is standardized by the training loop (`train.standardize_targets`),
as the recipe's target `Standardize`; its random target sign flip is left out too.

Size "small" = 28.47M parameters (the official TabICLv2: 28.6M).
"""

import functools

import torch

KUMO_REPO, KUMO_REVISION = "nvidia/Kumo-Tabular", "v1.0.1"


def clip_sigma_log(x: torch.Tensor, n_train: int, threshold: float = 4.0) -> torch.Tensor:
    """sdm's ClipSigma(threshold, method="log") fitted on the context rows of every table: bounds mean +- threshold * std of the values within
    a first set of bounds (sample std), widened by log1p(|x|)."""
    ctx = x[:, :n_train]
    count = ctx.shape[1]
    mean = ctx.mean(1, keepdim=True)
    std = ((ctx - mean).square().sum(1, keepdim=True) / max(count - 1, 1)).sqrt().clamp(min=1e-6)
    keep = (ctx >= mean - threshold * std) & (ctx <= mean + threshold * std)
    n = keep.sum(1, keepdim=True)
    kept_mean = torch.where(keep, ctx, torch.zeros_like(ctx)).sum(1, keepdim=True) / n.clamp(min=1)
    centered = torch.where(keep, ctx - kept_mean, torch.zeros_like(ctx))
    kept_std = (centered.square().sum(1, keepdim=True) / (n - 1).clamp(min=1)).sqrt().clamp(min=1e-6)
    mean, std = torch.where(n > 0, kept_mean, mean), torch.where(n > 0, kept_std, std)
    lower, upper = mean - threshold * std, mean + threshold * std
    log_abs = x.abs().log1p()
    return torch.minimum(log_abs + upper, torch.maximum(lower - log_abs, x))


def preprocess(x: torch.Tensor, n_train: int) -> torch.Tensor:
    """The deterministic part of Kumo's feature recipe, fitted on each table's context rows (in float64, as the recipe)."""
    x64 = x.double()
    ctx = x64[:, :n_train]
    mean = ctx.mean(1, keepdim=True)
    scale = ctx.std(1, unbiased=False, keepdim=True) + 1e-6
    z = ((x64 - mean) / scale).clamp(-100.0, 100.0)
    return clip_sigma_log(z, n_train).float()


class KumoAdapter(torch.nn.Module):
    """Kumo Tabular's regression module with NanoTabICLv2's `forward(x [B, rows, F], y_train [B, n_train]) -> [B, n_test, 999]`."""

    def __init__(self, size: str = "small", pretrained: bool = True):
        super().__init__()
        from sdm.models import KumoTabular

        self.size = size
        wrapper = KumoTabular(task="regression", size=size, pretrained=pretrained, device="cpu")
        (self.kumo,) = wrapper.models.values()

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        n_train = y.shape[1]
        x = preprocess(x, n_train)
        mask = torch.zeros(x.shape[0], x.shape[-1], dtype=torch.bool, device=x.device)
        return self.kumo(x, y, mask)

    def checkpoint_activations(self) -> None:
        """Activation checkpointing of every attention block (gradients unchanged)."""
        from sdm.nn.attention import TransformerBlock

        for module in self.kumo.modules():
            if isinstance(module, TransformerBlock):
                module.forward = functools.partial(torch.utils.checkpoint.checkpoint, module.forward, use_reentrant=False)
