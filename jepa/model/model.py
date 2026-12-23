"""Full Action-Conditioned JEPA world model."""
from __future__ import annotations

import copy
import math
import torch
from torch import nn

from jepa.model.encoder import PatchViTEncoder, gather_tokens
from jepa.model.heads import TaskHeads
from jepa.model.losses import (
    compute_task_losses,
    masked_mean,
    metric_values,
    patch_vicreg_loss,
)
from jepa.model.masking import sample_block_masks
from jepa.model.predictor import ActionDynamicsPredictor, SpatialJEPAPredictor

NUM_ACTIONS = 10
FRAME_STACK = 4
FRAME_GAP = 4
IMG_SIZE = 128


def ema_decay_schedule(step: int, total_steps: int, decay_start: float, decay_end: float) -> float:
    """Cosine ramp from decay_start to decay_end across training updates."""
    if total_steps <= 1 or decay_end <= decay_start:
        return float(decay_start)
    progress = min(max(step / max(total_steps - 1, 1), 0.0), 1.0)
    cosine = 0.5 * (1.0 - math.cos(math.pi * progress))
    return float(decay_start + (decay_end - decay_start) * cosine)


class ActionConditionedJEPA(nn.Module):
    """Joint Embedding Predictive Architecture with spatial masking, action dynamics, and task heads."""

    def __init__(
        self,
        latent_dim: int = 256,
        img_size: int = IMG_SIZE,
        patch_size: int = 16,
        encoder_depth: int = 4,
        encoder_heads: int = 4,
        hidden_width: int = 256,
        blocks: int = 3,
        spatial_blocks: int = 2,
        predictor_heads: int = 4,
        num_actions: int = NUM_ACTIONS,
        in_channels: int = FRAME_STACK,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_actions = num_actions

        self.encoder = PatchViTEncoder(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=latent_dim,
            depth=encoder_depth,
            num_heads=encoder_heads,
        )
        self.target_encoder = copy.deepcopy(self.encoder).requires_grad_(False)
        self.target_encoder.eval()

        self.grid_size = self.encoder.grid_size
        self.num_patches = self.encoder.num_patches

        self.spatial_predictor = SpatialJEPAPredictor(
            grid_size=self.grid_size,
            embed_dim=latent_dim,
            predictor_dim=hidden_width,
            depth=spatial_blocks,
            num_heads=predictor_heads,
        )
        self.dynamics = ActionDynamicsPredictor(
            grid_size=self.grid_size,
            embed_dim=latent_dim,
            predictor_dim=hidden_width,
            depth=blocks,
            num_heads=predictor_heads,
            num_actions=num_actions,
        )
        self.heads = TaskHeads(
            embed_dim=latent_dim,
            hidden_dim=hidden_width,
            num_actions=num_actions,
        )

    def train(self, mode: bool = True) -> 'ActionConditionedJEPA':
        super().train(mode)
        self.target_encoder.eval()
        return self

    def compile_submodules(self, **compile_kwargs) -> 'ActionConditionedJEPA':
        """Compile compute-heavy ViT and head submodules in place without changing state_dict keys."""
        for module in (
            self.encoder,
            self.target_encoder,
            self.spatial_predictor,
            self.dynamics,
            self.heads.pool,
            self.heads.reward_net,
            self.heads.continuation_net,
            self.heads.value_net,
        ):
            module.compile(**compile_kwargs)
        return self

    @torch.no_grad()
    def update_target(self, decay: float) -> None:
        for target, online in zip(
            self.target_encoder.parameters(), self.encoder.parameters(), strict=True
        ):
            target.lerp_(online, 1.0 - decay)

    def encode(self, frames: torch.Tensor, patch_indices: torch.Tensor | None = None) -> torch.Tensor:
        return self.encoder(frames, patch_indices=patch_indices)

    @torch.no_grad()
    def encode_target(self, frames: torch.Tensor) -> torch.Tensor:
        return self.target_encoder(frames)

    @torch.no_grad()
    def encode_all_targets(self, frames: torch.Tensor, max_chunk: int = 2048) -> torch.Tensor:
        """Encode (B, T, C, H_img, W_img) frames in a single batched target_encoder pass."""
        batch, steps = frames.shape[0], frames.shape[1]
        flat = frames.flatten(0, 1)
        if flat.shape[0] <= max_chunk:
            encoded = self.encode_target(flat)
        else:
            encoded = torch.cat([self.encode_target(chunk) for chunk in flat.split(max_chunk)])
        return encoded.reshape(batch, steps, self.num_patches, self.latent_dim)

    @torch.no_grad()
    def future_targets(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: (B, H+1, C, H_img, W_img) -> targets: (B, H, N, D)
        return self.encode_all_targets(frames[:, 1:])

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.dynamics(z, action)

    def rollout(
        self,
        initial: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressively roll patch latents forward for actions.shape[1] steps."""
        z = initial
        states = []
        for step in range(actions.shape[1]):
            predicted = self.dynamics(z, actions[:, step])
            if mask is not None:
                z = torch.where(mask[:, step, None, None].bool(), predicted, z)
            else:
                z = predicted
            states.append(z)
        return torch.stack(states, dim=1)

    def objective(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
        variance_weight: float = 1.0,
        covariance_weight: float = 0.04,
        std_target: float = 1.0,
        *,
        mask_ratio: float = 0.5,
        mask_blocks: int = 4,
        spatial_weight: float = 1.0,
        task_weight: float = 1.0,
        rewards: torch.Tensor | None = None,
        terminals: torch.Tensor | None = None,
        returns: torch.Tensor | None = None,
        value_mask: torch.Tensor | None = None,
        v0_mask: torch.Tensor | None = None,
        has_rewards: bool = False,
        detach_task_heads: bool = True,
        mask_generator: torch.Generator | None = None,
        embeddings: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        tensor_metrics: bool = False,
    ) -> tuple[torch.Tensor, dict]:
        # frames: (B, H+1, C, H_img, W_img); actions, mask: (B, H).
        need_spatial = mask_ratio > 0 and spatial_weight > 0
        if embeddings is None:
            initial = self.encode(frames[:, 0])
            if need_spatial:
                all_targets = self.encode_all_targets(frames)
                initial_target = all_targets[:, 0]
                targets = all_targets[:, 1:]
            else:
                initial_target = None
                targets = self.future_targets(frames)
        else:
            initial, initial_target, targets = embeddings

        if need_spatial:
            block_mask = sample_block_masks(
                frames.shape[0],
                self.grid_size,
                self.grid_size,
                mask_ratio=mask_ratio,
                num_blocks=mask_blocks,
                device=frames.device,
                generator=mask_generator,
            )
            ctx_tokens = self.encode(frames[:, 0], patch_indices=block_mask.context_indices)
            pred_masked = self.spatial_predictor(
                ctx_tokens, block_mask.context_indices, block_mask.target_indices
            )
            if initial_target is None:
                initial_target = self.encode_target(frames[:, 0])
            tgt_masked = gather_tokens(initial_target, block_mask.target_indices)
            spatial_mse = (pred_masked.float() - tgt_masked.float()).square().mean()
        else:
            spatial_mse = torch.zeros((), device=frames.device, dtype=torch.float32)

        rolled = self.rollout(initial, actions, mask)
        step_errors = (rolled.float() - targets.float()).square().mean(dim=(-1, -2))
        latent_mse = masked_mean(step_errors, mask.float())

        variance, covariance, std = patch_vicreg_loss(initial, std_target)

        task = compute_task_losses(
            self.heads,
            initial,
            rolled,
            actions,
            mask,
            rewards=rewards,
            terminals=terminals,
            returns=returns,
            value_mask=value_mask,
            v0_mask=v0_mask,
            has_rewards=has_rewards,
            detach_latents=detach_task_heads,
        )

        loss = (
            latent_mse
            + spatial_weight * spatial_mse
            + variance_weight * variance
            + covariance_weight * covariance
            + task_weight * task['task_loss']
        )

        metrics = {
            'latent_mse': latent_mse.detach(),
            'spatial_mse': spatial_mse.detach(),
            'variance': variance.detach(),
            'covariance': covariance.detach(),
            'latent_std': std.mean().detach(),
            'below_target_fraction': (std < std_target).float().mean().detach(),
            'reward_loss': task['reward_loss'].detach(),
            'continuation_loss': task['continuation_loss'].detach(),
            'value_loss': task['value_loss'].detach(),
        }
        return loss, metrics if tensor_metrics else metric_values(metrics)

    @torch.no_grad()
    def rollout_metrics(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        mask: torch.Tensor,
        embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        tensor_metrics: bool = False,
    ) -> dict:
        if embeddings is None:
            z = self.encode(frames[:, 0])
            targets = self.future_targets(frames)
        else:
            z, targets = embeddings

        persistence = z
        shuffled = z
        wrong_actions = actions.roll(1, 0) if len(actions) > 1 else (actions + 1) % self.num_actions
        result = {}
        sums = {'latent_mse': 0.0, 'persistence_mse': 0.0, 'shuffled_action_mse': 0.0}
        count = 0.0
        for step in range(actions.shape[1]):
            valid = mask[:, step]
            z = torch.where(valid[:, None, None].bool(), self.dynamics(z, actions[:, step]), z)
            shuffled = torch.where(
                valid[:, None, None].bool(), self.dynamics(shuffled, wrong_actions[:, step]), shuffled
            )
            count = count + valid.sum()
            for name, prediction in (
                ('latent_mse', z),
                ('persistence_mse', persistence),
                ('shuffled_action_mse', shuffled),
            ):
                err = (prediction.float() - targets[:, step].float()).square().mean(dim=(-1, -2))
                sums[name] = sums[name] + (err * valid.float()).sum()
            if step + 1 in (1, 5, 15):
                for name, value in sums.items():
                    result[f'{name}_{step + 1}'] = (value, count)

        if tensor_metrics:
            return result
        flat = metric_values(
            {f'{key}/{i}': value for key, pair in result.items() for i, value in enumerate(pair)}
        )
        return {key: (flat[f'{key}/0'], flat[f'{key}/1']) for key in result}
