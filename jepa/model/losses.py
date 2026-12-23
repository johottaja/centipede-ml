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
        z_tokens = z.float().unsqueeze(1)
        z_pool = z.float()
    elif z.ndim == 3:
        z_tokens = z.float()
        z_pool = z_tokens.mean(dim=1)
    else:
        raise ValueError(f'Expected 2D or 3D embeddings, got shape {tuple(z.shape)}.')

    std = (z_tokens.var(dim=0, unbiased=False) + 1e-4).sqrt()
    variance = F.relu(std_target - std).mean()

    centered = z_pool - z_pool.mean(dim=0)
    with torch.amp.autocast(device_type=z_pool.device.type, enabled=False):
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
    v0_mask: torch.Tensor | None = None,
    has_rewards: bool = False,
    detach_latents: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute continuation, reward, and value losses on rollout latents."""
    device = initial.device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    z0 = initial.detach() if detach_latents else initial
    z_roll = rolled_latents.detach() if detach_latents else rolled_latents
    batch, horizon = actions.shape

    flat_z = z_roll.reshape(batch * horizon, z_roll.shape[2], z_roll.shape[3])
    flat_actions = actions.reshape(batch * horizon)
    flat_mask = mask.reshape(batch * horizon).float()

    need_cont = terminals is not None
    need_reward = has_rewards and rewards is not None
    need_value = has_rewards and returns is not None
    need_vh = need_value and returns.shape[1] > 1

    use_summary = (
        hasattr(heads, 'summarize')
        and hasattr(heads, 'reward_from_summary')
        and hasattr(heads, 'continuation_logit_from_summary')
        and hasattr(heads, 'value_from_summary')
    )
    flat_summary = (
        heads.summarize(flat_z)
        if use_summary and (need_cont or need_reward or need_vh)
        else None
    )

    if need_cont:
        cont_logits = (
            heads.continuation_logit_from_summary(flat_summary).float()
            if flat_summary is not None
            else heads.predict_continuation_logit(flat_z).float()
        )
        cont_targets = 1.0 - terminals.reshape(batch * horizon).float()
        cont_per_step = F.binary_cross_entropy_with_logits(cont_logits, cont_targets, reduction='none')
        continuation_loss = masked_mean(cont_per_step, flat_mask)
    else:
        continuation_loss = zero

    if need_reward:
        pred_rewards = (
            heads.reward_from_summary(flat_summary, flat_actions).float()
            if flat_summary is not None
            else heads.predict_reward(flat_z, flat_actions).float()
        )
        rew_per_step = F.smooth_l1_loss(pred_rewards, rewards.reshape(batch * horizon).float(), reduction='none')
        reward_loss = masked_mean(rew_per_step, flat_mask)
    else:
        reward_loss = zero

    if need_value:
        pred_v0 = (
            heads.value_from_summary(heads.summarize(z0)).float()
            if use_summary
            else heads.predict_value(z0).float()
        )
        v0_per_item = F.smooth_l1_loss(pred_v0, returns[:, 0].float(), reduction='none')
        v0_m = torch.ones_like(v0_per_item) if v0_mask is None else v0_mask.reshape(batch).float()
        v0_count = v0_m.sum()
        v0_active = (v0_count > 0).to(v0_per_item.dtype)
        v0_loss = (v0_per_item * v0_m).sum() / v0_count.clamp_min(1.0)
        if need_vh:
            pred_vh = (
                heads.value_from_summary(flat_summary).float()
                if flat_summary is not None
                else heads.predict_value(flat_z).float()
            )
            vh_per_step = F.smooth_l1_loss(
                pred_vh, returns[:, 1:].reshape(batch * horizon).float(), reduction='none'
            )
            v_mask = (value_mask if value_mask is not None else mask).reshape(batch * horizon).float()
            vh_count = v_mask.sum()
            vh_active = (vh_count > 0).to(vh_per_step.dtype)
            vh_loss = (vh_per_step * v_mask).sum() / vh_count.clamp_min(1.0)
            denom = (v0_active + vh_active).clamp_min(1.0)
            value_loss = (v0_active * v0_loss + vh_active * vh_loss) / denom
        else:
            value_loss = v0_active * v0_loss
    else:
        value_loss = zero

    return {
        'continuation_loss': continuation_loss,
        'reward_loss': reward_loss,
        'value_loss': value_loss,
        'task_loss': continuation_loss + reward_loss + value_loss,
    }
