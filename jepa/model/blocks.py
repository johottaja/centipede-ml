"""Shared Transformer and positional-embedding building blocks for JEPA."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


def build_2d_sincos_pos_embed(grid_h: int, grid_w: int, embed_dim: int) -> torch.Tensor:
    """Return fixed 2D sine-cosine positional embeddings of shape (1, grid_h * grid_w, embed_dim)."""
    if embed_dim % 4 != 0:
        raise ValueError(f'embed_dim ({embed_dim}) must be divisible by 4 for 2D sincos embeddings.')
    quarter = embed_dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / max(quarter, 1)
    omega = 1.0 / (10000.0 ** omega)

    ys = torch.arange(grid_h, dtype=torch.float32)
    xs = torch.arange(grid_w, dtype=torch.float32)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

    out_y = grid_y.reshape(-1, 1) * omega.unsqueeze(0)
    out_x = grid_x.reshape(-1, 1) * omega.unsqueeze(0)
    pos = torch.cat((out_y.sin(), out_y.cos(), out_x.sin(), out_x.cos()), dim=-1)
    return pos.unsqueeze(0)


class MultiHeadAttention(nn.Module):
    """Standard multi-head self-attention backed by PyTorch SDPA."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f'dim ({dim}) must be divisible by num_heads ({num_heads}).')
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v)
        return self.proj(attended.transpose(1, 2).reshape(batch, tokens, dim))


class FeedForward(nn.Module):
    """Two-layer GELU MLP used inside Transformer blocks."""

    def __init__(self, dim: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        hidden = max(int(round(dim * mlp_ratio)), dim)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm ViT Transformer block."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = FeedForward(dim, mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class AdaLNTransformerBlock(nn.Module):
    """Action-conditioned Transformer block using adaptive LayerNorm modulation."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, init_gate: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = MultiHeadAttention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = FeedForward(dim, mlp_ratio)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self._init_modulation(dim, init_gate)

    def _init_modulation(self, dim: int, init_gate: float) -> None:
        linear = self.modulation[1]
        nn.init.normal_(linear.weight, mean=0.0, std=0.05)
        nn.init.zeros_(linear.bias)
        with torch.no_grad():
            # Start near identity for stable multi-step rollouts while preserving strong step-1 action signal.
            linear.bias[2 * dim:3 * dim].fill_(init_gate)
            linear.bias[5 * dim:6 * dim].fill_(init_gate)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.modulation(cond).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(_modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(_modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


def init_transformer_weights(module: nn.Module) -> None:
    """Apply standard ViT truncated-normal / Xavier initialization."""
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Conv2d):
        fan_out = module.kernel_size[0] * module.kernel_size[1] * module.out_channels
        nn.init.normal_(module.weight, mean=0.0, std=math.sqrt(2.0 / max(fan_out, 1)))
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.trunc_normal_(module.weight, std=0.02)
