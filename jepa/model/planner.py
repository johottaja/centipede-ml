"""Discrete-action Cross-Entropy Method (CEM) MPC planner in JEPA latent space."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from jepa.model.model import ActionConditionedJEPA, NUM_ACTIONS


@dataclass(frozen=True)
class PlanResult:
    """Output of a single latent-space MPC planning step."""

    action: int
    expected_return: float
    survival_prob: float
    action_probs: np.ndarray  # shape (num_actions,) for the immediate step


class CategoricalCEMPlanner:
    """Plans discrete Centipede actions by rolling candidate sequences through JEPA dynamics."""

    def __init__(
        self,
        model: ActionConditionedJEPA,
        *,
        horizon: int = 8,
        num_samples: int = 64,
        num_elites: int = 12,
        iterations: int = 3,
        gamma: float = 0.99,
        momentum: float = 0.5,
        min_prob: float = 0.02,
        survival_bonus: float = 0.0,
        use_reward: bool = True,
        warm_start: bool = True,
        seed: int | None = None,
    ) -> None:
        if horizon < 1:
            raise ValueError('horizon must be >= 1')
        if num_samples < 2:
            raise ValueError('num_samples must be >= 2')
        if not 1 <= num_elites <= num_samples:
            raise ValueError('num_elites must be in [1, num_samples]')
        if iterations < 1:
            raise ValueError('iterations must be >= 1')

        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.num_elites = num_elites
        self.iterations = iterations
        self.gamma = gamma
        self.momentum = momentum
        self.min_prob = min_prob
        self.survival_bonus = survival_bonus
        self.use_reward = use_reward
        self.warm_start = warm_start
        self.num_actions = model.num_actions if hasattr(model, 'num_actions') else NUM_ACTIONS
        self._generator = torch.Generator()
        if seed is not None:
            self._generator.manual_seed(seed)
        else:
            self._generator.seed()
        self._prev_probs: torch.Tensor | None = None

    def reset(self) -> None:
        """Clear warm-start action distribution between episodes."""
        self._prev_probs = None

    def _initial_probs(self, device: torch.device) -> torch.Tensor:
        uniform = torch.full(
            (self.horizon, self.num_actions), 1.0 / self.num_actions, device=device, dtype=torch.float32
        )
        if not self.warm_start or self._prev_probs is None or self.horizon == 1:
            return uniform
        probs = uniform.clone()
        probs[:-1] = self._prev_probs[1:].to(device)
        return probs

    def _sample_candidates(self, probs: torch.Tensor, iteration: int) -> torch.Tensor:
        # Sample on CPU with deterministic generator, then transfer small (K, H) int64 matrix.
        cpu_probs = probs.detach().cpu()
        sampled = torch.multinomial(
            cpu_probs, self.num_samples, replacement=True, generator=self._generator
        ).T  # (K, H)
        if iteration == 0 and self.num_samples >= self.num_actions:
            constant = torch.arange(self.num_actions, dtype=torch.long).unsqueeze(1).expand(-1, self.horizon)
            sampled[:self.num_actions] = constant
        return sampled.to(probs.device)

    @torch.inference_mode()
    def _evaluate_candidates(
        self, z0: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = candidates.shape[0]
        device = z0.device
        z = z0.expand(batch, -1, -1)
        discount = torch.ones(batch, device=device, dtype=z.dtype)
        survival = torch.ones(batch, device=device, dtype=z.dtype)
        total = torch.zeros(batch, device=device, dtype=z.dtype)
        effective_survival_bonus = self.survival_bonus if self.use_reward else max(self.survival_bonus, 1.0)

        for step in range(self.horizon):
            action = candidates[:, step]
            z_next = self.model.predict_next(z, action)
            c_prob = torch.sigmoid(self.model.heads.predict_continuation_logit(z_next))
            if self.use_reward:
                r_hat = self.model.heads.predict_reward(z_next, action)
            else:
                r_hat = torch.zeros(batch, device=device, dtype=z.dtype)
            total = total + discount * (r_hat + effective_survival_bonus * c_prob)
            survival = survival * c_prob
            discount = discount * self.gamma * c_prob
            z = z_next

        if self.use_reward:
            total = total + discount * self.model.heads.predict_value(z)
        return total, survival

    @torch.inference_mode()
    def plan(self, frame_stack: torch.Tensor) -> PlanResult:
        """Plan the best action for a single observation frame stack of shape (4, H, W) or (1, 4, H, W)."""
        if frame_stack.ndim == 3:
            frame_stack = frame_stack.unsqueeze(0)
        device = next(self.model.parameters()).device
        obs = frame_stack.to(device=device, dtype=torch.float32)
        if obs.max() > 1.5:
            obs = obs / 255.0

        z0 = self.model.encode(obs)
        probs = self._initial_probs(device)

        best_score = float('-inf')
        best_action = 0
        best_survival = 1.0

        for iteration in range(self.iterations):
            candidates = self._sample_candidates(probs, iteration)
            scores, survivals = self._evaluate_candidates(z0, candidates)

            top_idx = torch.argmax(scores)
            top_score = float(scores[top_idx].item())
            if top_score > best_score:
                best_score = top_score
                best_action = int(candidates[top_idx, 0].item())
                best_survival = float(survivals[top_idx].item())

            elites = candidates[torch.topk(scores, self.num_elites).indices]  # (E, H)
            one_hot = torch.nn.functional.one_hot(elites, self.num_actions).float()
            empirical = one_hot.mean(dim=0)  # (H, A)
            probs = (1.0 - self.momentum) * probs + self.momentum * empirical
            probs = probs.clamp_min(self.min_prob)
            probs = probs / probs.sum(dim=-1, keepdim=True)

        self._prev_probs = probs.detach()
        return PlanResult(
            action=best_action,
            expected_return=best_score,
            survival_prob=best_survival,
            action_probs=probs[0].detach().cpu().numpy(),
        )
