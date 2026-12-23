"""Spatial masked predictor and action-conditioned temporal dynamics predictor."""
from __future__ import annotations

import torch
from torch import nn

from jepa.model.blocks import (
    AdaLNTransformerBlock,
    TransformerBlock,
    build_2d_sincos_pos_embed,
    init_transformer_weights,
)
from jepa.model.encoder import gather_tokens


class SpatialJEPAPredictor(nn.Module):
    """Narrow-bottleneck Transformer predicting masked target patch embeddings from visible context patches."""

    def __init__(
        self,
        grid_size: int,
        embed_dim: int = 256,
        predictor_dim: int = 256,
        depth: int = 2,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.input_proj = nn.Linear(embed_dim, predictor_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_dim))
        self.register_buffer(
            'pos_embed',
            build_2d_sincos_pos_embed(grid_size, grid_size, predictor_dim),
            persistent=False,
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(predictor_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(predictor_dim)
        self.output_proj = nn.Linear(predictor_dim, embed_dim)
        self.apply(init_transformer_weights)
        nn.init.trunc_normal_(self.mask_token, std=0.02)

    def forward(
        self,
        context_tokens: torch.Tensor,
        context_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        batch = context_tokens.shape[0]
        n_target = target_indices.shape[1]
        ctx = self.input_proj(context_tokens) + gather_tokens(self.pos_embed, context_indices)
        queries = self.mask_token.expand(batch, n_target, -1) + gather_tokens(self.pos_embed, target_indices)
        seq = torch.cat((ctx, queries), dim=1)
        for block in self.blocks:
            seq = block(seq)
        predicted = self.norm(seq[:, -n_target:])
        return self.output_proj(predicted)


class ActionDynamicsPredictor(nn.Module):
    """Action-conditioned residual Transformer predicting next-step spatial patch latents."""

    def __init__(
        self,
        grid_size: int,
        embed_dim: int = 256,
        predictor_dim: int = 256,
        depth: int = 3,
        num_heads: int = 4,
        num_actions: int = 10,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.num_patches = grid_size * grid_size
        self.num_actions = num_actions
        self.input_proj = nn.Linear(embed_dim, predictor_dim)
        self.register_buffer(
            'pos_embed',
            build_2d_sincos_pos_embed(grid_size, grid_size, predictor_dim),
            persistent=False,
        )
        self.action_embed = nn.Embedding(num_actions, predictor_dim)
        self.action_mlp = nn.Sequential(
            nn.Linear(predictor_dim, predictor_dim),
            nn.SiLU(),
            nn.Linear(predictor_dim, predictor_dim),
            nn.LayerNorm(predictor_dim),
        )
        self.blocks = nn.ModuleList(
            [AdaLNTransformerBlock(predictor_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(predictor_dim)
        self.delta_proj = nn.Linear(predictor_dim, embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        self.input_proj.apply(init_transformer_weights)
        nn.init.normal_(self.action_embed.weight, mean=0.0, std=0.5)
        for layer in self.action_mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
        self.delta_proj.apply(init_transformer_weights)
        for block in self.blocks:
            block.attn.apply(init_transformer_weights)
            block.mlp.apply(init_transformer_weights)
            block._init_modulation(block.attn.proj.out_features, init_gate=0.1)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        # z: (B, N, embed_dim), action: (B,) -> next_z: (B, N, embed_dim)
        h = self.input_proj(z) + self.pos_embed
        cond = self.action_mlp(self.action_embed(action.long()))
        for block in self.blocks:
            h = block(h, cond)
        return z + self.delta_proj(self.norm(h))
