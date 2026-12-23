"""JEPA prediction, VICReg anti-collapse, and task-head losses."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def metric_values(metrics: dict) -> dict[str, float]:
    """Transfer scalar metrics together instead of synchronizing for every scalar."""
    keys = list(metrics)
    if not keys:
        return {}
    reference = next((v for v in metrics.values() if isinstance(v, torch.Tensor)), None)
    if reference is None:
        return {k: float(v) for k, v in metrics.items()}
    values = torch.stack(
        [torch.as_tensor(metrics[k], device=reference.device).detach().float() for k in keys]
    ).cpu().tolist()
    return dict(zip(keys, values, strict=True))


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Average per-element values over valid entries specified by a binary mask."""
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def patch_vicreg_loss(
    z: torch.Tensor,
    std_target: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch-wise VICReg regularization for patch tokens (B, N, D) or flat embeddings (B, D).

    Variance is enforced across the batch dimension at every spatial patch so static positional
    embeddings cannot mask representation collapse. Covariance decorrelates pooled channels across
    the batch.
    """
    if z.ndim == 2:
        z_tokens = z.unsqueeze(1)
        z_pool = z
    elif z.ndim == 3:
        z_tokens = z
        z_pool = z.mean(dim=1)
    else:
        raise ValueError(f'Expected 2D or 3D embeddings, got shape {tuple(z.shape)}.')

    std = (z_tokens.var(dim=0, unbiased=False) + 1e-4).sqrt()
    variance = F.relu(std_target - std).mean()

    centered = z_pool - z_pool.mean(dim=0)
    covariance = (centered.T @ centered) / max(len(z_pool) - 1, 1)
    off_diagonal = covariance - torch.diag_embed(covariance.diagonal())
    decorrelation = off_diagonal.square().sum() / z_pool.shape[-1]
    return variance, decorrelation, std


def compute_task_losses(
    heads,
    initial: torch.Tensor,
    rolled_latents: torch.Tensor,
    actions: torch.Tensor,
    mask: torch.Tensor,
    *,
    rewards: torch.Tensor | None = None,
    terminals: torch.Tensor | None = None,
    returns: torch.Tensor | None = None,
    value_mask: torch.Tensor | None = None,
    has_rewards: bool = False,
    detach_latents: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute continuation, reward, and value losses on rollout latents."""
    device = initial.device
    zero = torch.zeros((), device=device, dtype=initial.dtype)
    z0 = initial.detach() if detach_latents else initial
    z_roll = rolled_latents.detach() if detach_latents else rolled_latents
    batch, horizon = actions.shape

    flat_z = z_roll.reshape(batch * horizon, z_roll.shape[2], z_roll.shape[3])
    flat_actions = actions.reshape(batch * horizon)
    flat_mask = mask.reshape(batch * horizon)

    if terminals is not None:
        cont_logits = heads.predict_continuation_logit(flat_z)
        cont_targets = 1.0 - terminals.reshape(batch * horizon).to(cont_logits.dtype)
        cont_per_step = F.binary_cross_entropy_with_logits(cont_logits, cont_targets, reduction='none')
        continuation_loss = masked_mean(cont_per_step, flat_mask)
    else:
        continuation_loss = zero

    if has_rewards and rewards is not None:
        pred_rewards = heads.predict_reward(flat_z, flat_actions)
        rew_per_step = F.smooth_l1_loss(pred_rewards, rewards.reshape(batch * horizon), reduction='none')
        reward_loss = masked_mean(rew_per_step, flat_mask)
    else:
        reward_loss = zero

    if has_rewards and returns is not None:
        pred_v0 = heads.predict_value(z0)
        value_loss = F.smooth_l1_loss(pred_v0, returns[:, 0])
        if returns.shape[1] > 1:
            v_mask = (value_mask if value_mask is not None else mask).reshape(batch * horizon)
            if v_mask.sum() > 0:
                pred_vh = heads.predict_value(flat_z)
                vh_per_step = F.smooth_l1_loss(pred_vh, returns[:, 1:].reshape(batch * horizon), reduction='none')
                value_loss = 0.5 * (value_loss + masked_mean(vh_per_step, v_mask))
    else:
        value_loss = zero

    return {
        'continuation_loss': continuation_loss,
        'reward_loss': reward_loss,
        'value_loss': value_loss,
        'task_loss': continuation_loss + reward_loss + value_loss,
    }
