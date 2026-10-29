"""Compact transformer for the 55 age-region ILI series.

Each series' input window is cut into patches (as in PatchTST, Nie et al. 2023)
and every patch becomes one token. Each block alternates two attention steps:

- temporal: tokens of the same series attend to each other across patches;
- cross-series: at the same patch, the 55 series attend to each other.

The cross-series attention weights are kept so we can check later which age
groups the model looks at when forecasting the others.
"""
import math

import torch
import torch.nn as nn

from src.data import AGE_GROUPS, REGIONS, SERIES, split_series

WEEKS_PER_YEAR = 365.25 / 7


class AttentionLayer(nn.Module):
    """Pre-norm self-attention + feed-forward, with optional attention weights."""

    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, need_weights=False):
        h = self.norm1(x)
        out, weights = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=True)
        x = x + self.drop(out)
        x = x + self.drop(self.ff(self.norm2(x)))
        return x, weights


class Block(nn.Module):
    """Temporal attention followed by cross-series attention."""

    def __init__(self, d_model, n_heads, d_ff, dropout, cross_series=True):
        super().__init__()
        self.temporal = AttentionLayer(d_model, n_heads, d_ff, dropout)
        self.cross = AttentionLayer(d_model, n_heads, d_ff, dropout) if cross_series else None

    def forward(self, x, need_weights=False):
        B, S, N, D = x.shape
        t, _ = self.temporal(x.reshape(B * S, N, D))
        x = t.reshape(B, S, N, D)
        if self.cross is None:
            return x, None

        # (B, S, N, D) -> (B*N, S, D): series attend to each other at each patch.
        c = x.permute(0, 2, 1, 3).reshape(B * N, S, D)
        c, weights = self.cross(c, need_weights=need_weights)
        x = c.reshape(B, N, S, D).permute(0, 2, 1, 3)
        if weights is not None:
            weights = weights.reshape(B, N, S, S)
        return x, weights


class FluTransformer(nn.Module):
    """Forecast the next H weeks of all series from the last L weeks.

    Input x is (B, L, S) on the scaled (log1p + z-score) axis, plus the week of
    year of every input week (B, L). Output is (B, H, S) on the same axis. The
    model predicts the change from the last observed week, so an untrained model
    starts out close to the naive forecast.
    """

    def __init__(
        self,
        series=SERIES,
        L=52,
        H=4,
        patch_len=4,
        d_model=128,
        n_heads=4,
        n_blocks=3,
        d_ff=256,
        dropout=0.1,
        cross_series=True,
    ):
        super().__init__()
        if L % patch_len:
            raise ValueError("L must be a multiple of patch_len")
        self.L, self.H, self.patch_len = L, H, patch_len
        self.n_patches = L // patch_len
        S = len(series)

        # Series that are not one of the five age groups (e.g. region totals for
        # the no-age variant) share an extra "all ages" embedding.
        names = [split_series(s) for s in series]
        regions = [REGIONS.index(r) for r, _ in names]
        ages = [AGE_GROUPS.index(a) if a in AGE_GROUPS else len(AGE_GROUPS) for _, a in names]
        self.register_buffer("region_ids", torch.tensor(regions))
        self.register_buffer("age_ids", torch.tensor(ages))

        self.patch_proj = nn.Linear(patch_len, d_model)
        self.region_emb = nn.Embedding(len(REGIONS), d_model)
        self.age_emb = nn.Embedding(len(AGE_GROUPS) + 1, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(self.n_patches, d_model))
        self.season_proj = nn.Linear(2, d_model)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, d_ff, dropout, cross_series) for _ in range(n_blocks)
        )
        self.norm = nn.LayerNorm(d_model)

        # One linear head per series: flattened patch tokens -> H weeks.
        fan_in = self.n_patches * d_model
        self.head_w = nn.Parameter(torch.zeros(S, fan_in, H))
        self.head_b = nn.Parameter(torch.zeros(S, H))
        nn.init.normal_(self.pos_emb, std=0.02)
        nn.init.normal_(self.head_w, std=0.02 / math.sqrt(fan_in))

    def embed(self, x, week_of_year):
        B, _, S = x.shape
        P, N = self.patch_len, self.n_patches
        patches = x.permute(0, 2, 1).reshape(B, S, N, P)
        tokens = self.patch_proj(patches)

        # Season position of each patch, from the week of year of its last week.
        w = week_of_year[:, P - 1 :: P].float() * (2 * math.pi / WEEKS_PER_YEAR)
        season = self.season_proj(torch.stack([torch.sin(w), torch.cos(w)], dim=-1))

        tokens = (
            tokens
            + self.region_emb(self.region_ids)[None, :, None, :]
            + self.age_emb(self.age_ids)[None, :, None, :]
            + self.pos_emb[None, None]
            + season[:, None]
        )
        return self.drop(tokens)

    def forward(self, x, week_of_year, return_attention=False):
        h = self.embed(x, week_of_year)
        attention = []
        for block in self.blocks:
            h, weights = block(h, need_weights=return_attention)
            attention.append(weights)
        h = self.norm(h).flatten(2)  # (B, S, N*D)

        delta = torch.einsum("bsf,sfh->bsh", h, self.head_w) + self.head_b
        out = x[:, -1, :, None] + delta  # (B, S, H)
        out = out.permute(0, 2, 1)
        if return_attention:
            return out, attention
        return out


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
