"""Patch-based Vision Transformer encoder for JEPA context and target branches."""
from __future__ import annotations

import torch
from torch import nn

from jepa.model.blocks import (
    TransformerBlock,
    build_2d_sincos_pos_embed,
    init_transformer_weights,
)


def gather_tokens(tokens: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Gather token vectors at per-sample indices: (B or 1, N, D) + (B, K) -> (B, K, D)."""
    if tokens.shape[0] == 1 and indices.shape[0] > 1:
        tokens = tokens.expand(indices.shape[0], -1, -1)
    return torch.gather(tokens, dim=1, index=indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


class PatchViTEncoder(nn.Module):
    """Encodes 4-frame stacks into spatial patch tokens, optionally keeping only visible context patches."""

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 16,
        in_channels: int = 4,
        embed_dim: int = 256,
        depth: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f'img_size ({img_size}) must be divisible by patch_size ({patch_size}).')
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

        self.patch_embed = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.register_buffer(
            'pos_embed',
            build_2d_sincos_pos_embed(self.grid_size, self.grid_size, embed_dim),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.apply(init_transformer_weights)

    def forward(self, x: torch.Tensor, patch_indices: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, C, H, W) -> tokens: (B, N or N_ctx, embed_dim)
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        if patch_indices is not None:
            tokens = gather_tokens(tokens, patch_indices)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)
