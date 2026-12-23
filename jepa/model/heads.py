"""Task readout heads (reward, continuation, value) on JEPA latent patch grids."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class AttentionPool(nn.Module):
    """Single-query attention pooling over spatial patch tokens (B, N, D) -> (B, D)."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.norm = nn.LayerNorm(embed_dim)
        self.key = nn.Linear(embed_dim, embed_dim)
        self.value = nn.Linear(embed_dim, embed_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(z)
        k = self.key(tokens)
        v = self.value(tokens)
        q = self.query.to(dtype=k.dtype).expand(z.shape[0], -1, -1)
        pooled = F.scaled_dot_product_attention(q, k, v)
        return pooled.squeeze(1)


class TaskHeads(nn.Module):
    """Predicts step reward, survival (continuation), and discounted value from latent patch tokens."""

    def __init__(self, embed_dim: int = 256, hidden_dim: int = 256, num_actions: int = 10) -> None:
        super().__init__()
        self.num_actions = num_actions
        self.pool = AttentionPool(embed_dim)
        summary_dim = 2 * embed_dim

        self.reward_net = nn.Sequential(
            nn.LayerNorm(summary_dim + num_actions),
            nn.Linear(summary_dim + num_actions, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.continuation_net = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.value_net = nn.Sequential(
            nn.LayerNorm(summary_dim),
            nn.Linear(summary_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def summarize(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cat((z.mean(dim=1), self.pool(z)), dim=-1)

    def reward_from_summary(self, summary: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        act = F.one_hot(action.long(), self.num_actions).to(summary.dtype)
        return self.reward_net(torch.cat((summary, act), dim=-1)).squeeze(-1)

    def continuation_logit_from_summary(self, summary: torch.Tensor) -> torch.Tensor:
        return self.continuation_net(summary).squeeze(-1)

    def value_from_summary(self, summary: torch.Tensor) -> torch.Tensor:
        return self.value_net(summary).squeeze(-1)

    def predict_reward(self, z_next: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.reward_from_summary(self.summarize(z_next), action)

    def predict_continuation_logit(self, z_next: torch.Tensor) -> torch.Tensor:
        return self.continuation_logit_from_summary(self.summarize(z_next))

    def predict_value(self, z: torch.Tensor) -> torch.Tensor:
        return self.value_from_summary(self.summarize(z))
