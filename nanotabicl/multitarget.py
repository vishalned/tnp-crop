"""Multi-target NanoTabICL (exp_18b): one in-context model that predicts several targets per row at once.

The vendored NanoTabICLv2 (`model.py`, unchanged) embeds ONE scalar label per context row and outputs one set of quantiles per query row.
Here the label is a vector of `target_slots` values, any of them missing (NaN = not a target in this table): the label embeddings take
[values (NaN -> 0), present mask] (2 x slots inputs), and each slot's quantiles come from NanoTabICLv2's own output head (shared over the
slots) applied to the query embedding plus a learned slot embedding, so the model has about the parameters of the single-target one (mini:
3.1M). Everything else (cell embedding, column / row / ICL transformers, output norm and MLP) is NanoTabICLv2's own modules; `forward` mirrors
`NanoTabICLv2.forward` with the two label embeddings swapped and the slot embedding added before the head.

Use for self-supervised pretraining on all time steps of a hidden variable (`transforms.SelfSupervisedMultiTarget`). Given an ordinary
[B, n_train] label (yield at evaluation), it is slot 0 with the other slots missing, and the output is slot 0's [B, n_test, out_dim]
quantiles, so evaluation, `NanoTabICLRegressor` and the benchmark use it like the single-target model.
"""

import torch
import torch.nn as nn

from nanotabicl.checkpoint import NanoTabICL


class MultiTargetNanoTabICL(NanoTabICL):
    def __init__(self, target_slots: int, **config):
        super().__init__(**config)
        if config.get("max_classes", 0) != 0:
            raise ValueError("the multi-target model is for regression (max_classes=0).")
        self.target_slots = target_slots
        self.out_dim = config["out_dim"]
        embed_dim = self.x_embed.out_features
        icl_dim = self.out_ln.normalized_shape[0]
        self.y_embed_in = nn.Linear(2 * target_slots, embed_dim)
        self.y_embed_icl = nn.Linear(2 * target_slots, icl_dim)
        self.slot_embed = nn.Parameter(0.02 * torch.randn(target_slots, icl_dim))

    def label_features(self, y: torch.Tensor) -> torch.Tensor:
        """[B, n_train, slots] labels (NaN = missing) -> [B, n_train, 2 x slots] = [values with NaN -> 0, present mask]."""
        present = torch.isfinite(y)
        return torch.cat([torch.where(present, y, torch.zeros_like(y)), present.to(y.dtype)], dim=-1)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        single = y.dim() == 2
        if single:  # an ordinary label: slot 0
            y = torch.cat([y[..., None], torch.full((*y.shape, self.target_slots - 1), float("nan"), dtype=y.dtype, device=y.device)], -1)
        if self.official_feature_grouping:
            x = torch.roll(x, shifts=-1, dims=-1)
        labels = self.label_features(y)
        n_batch, n_rows, n_cols = x.shape
        n_train = y.shape[1]

        # ----- as NanoTabICLv2.forward, with the vector label embeddings
        x = (x - x[:, :n_train].mean(dim=1, keepdim=True)) / (x[:, :n_train].std(dim=1, unbiased=False, keepdim=True) + 1e-8)
        idxs = torch.arange(n_cols, dtype=torch.long, device=x.device)
        x = torch.stack([x[:, :, (idxs + (2 ** i - 1)) % n_cols] for i in range(self.feature_group_size)], dim=-1)
        emb = self.x_embed(x)
        emb[:, :n_train] += self.y_embed_in(labels[:, :, None, :])
        for block in self.col_blocks:
            emb = block.col_attn(emb, kv_max_idx=n_train)
        emb = torch.cat([self.row_cls_tokens.expand(n_batch, n_rows, -1, -1), emb], dim=2)
        for block in self.row_blocks[:-1]:
            emb = block.row_attn(emb)
        emb = self.row_blocks[-1].row_attn(emb, q_max_idx=self.row_cls_tokens.size(-2))
        emb = self.row_ln(emb).flatten(-2, -1)
        emb[:, :n_train] += self.y_embed_icl(labels)
        for block in self.icl_blocks[:-1]:
            emb = block(emb, kv_max_idx=n_train)
        emb = self.icl_blocks[-1](emb[:, n_train:], emb[:, :n_train])
        emb = self.out_ln(emb)
        if single:
            return self.out_mlp(emb + self.slot_embed[0])
        return self.out_mlp(emb[:, :, None, :] + self.slot_embed)  # [B, n_test, slots, out_dim]
