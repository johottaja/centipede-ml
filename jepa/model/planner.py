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
        self._seed = seed
        self._generator: torch.Generator | None = None
        self._prev_probs: torch.Tensor | None = None
        self._gammas: torch.Tensor | None = None
        self._gammas_key: tuple[torch.device, int, float] | None = None

    def reset(self) -> None:
        """Clear warm-start action distribution between episodes."""
        self._prev_probs = None

    def _get_generator(self, device: torch.device) -> torch.Generator:
        if self._generator is None or self._generator.device != device:
            gen = torch.Generator(device=device)
            if self._seed is not None:
                gen.manual_seed(self._seed)
            else:
                gen.seed()
            self._generator = gen
        return self._generator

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
        device = probs.device
        gen = self._get_generator(device)
        sampled = torch.multinomial(
            probs.float(), self.num_samples, replacement=True, generator=gen
        ).T  # (K, H)
        if iteration == 0 and self.num_samples >= self.num_actions:
            constant = torch.arange(self.num_actions, device=device, dtype=torch.long).unsqueeze(1).expand(
                -1, self.horizon
            )
            sampled[:self.num_actions] = constant
        return sampled

    def _get_gammas(self, device: torch.device) -> torch.Tensor:
        key = (device, self.horizon, self.gamma)
        if self._gammas is None or self._gammas_key != key:
            self._gammas = self.gamma ** torch.arange(self.horizon, device=device, dtype=torch.float32)
            self._gammas_key = key
        return self._gammas

    @torch.inference_mode()
    def _evaluate_candidates(
        self, z0: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch = candidates.shape[0]
        device = z0.device
        z = z0.expand(batch, -1, -1)
        effective_survival_bonus = self.survival_bonus if self.use_reward else max(self.survival_bonus, 1.0)
        heads = self.model.heads
        use_summary = (
            hasattr(heads, 'summarize')
            and hasattr(heads, 'continuation_logit_from_summary')
            and hasattr(heads, 'reward_from_summary')
            and hasattr(heads, 'value_from_summary')
        )

        if use_summary:
            states_list: list[torch.Tensor] = []
            for step in range(self.horizon):
                z = self.model.predict_next(z, candidates[:, step])
                states_list.append(z)
            states = torch.stack(states_list, dim=1)  # (K, H, N, D)
            flat_z = states.reshape(batch * self.horizon, states.shape[2], states.shape[3])
            flat_summary = heads.summarize(flat_z)
            c_probs = torch.sigmoid(heads.continuation_logit_from_summary(flat_summary)).float().reshape(
                batch, self.horizon
            )
            if self.use_reward:
                r_hats = heads.reward_from_summary(
                    flat_summary, candidates.reshape(batch * self.horizon)
                ).float().reshape(batch, self.horizon)
                v_term = heads.value_from_summary(flat_summary.reshape(batch, self.horizon, -1)[:, -1]).float()
            else:
                r_hats = torch.zeros((batch, self.horizon), device=device, dtype=torch.float32)

            ones = torch.ones((batch, 1), device=device, dtype=torch.float32)
            surv_before = torch.cat((ones, c_probs[:, :-1]), dim=1).cumprod(dim=1)
            survival = surv_before[:, -1] * c_probs[:, -1]
            gammas = self._get_gammas(device)
            discounts = surv_before * gammas
            total = (discounts * (r_hats + effective_survival_bonus * c_probs)).sum(dim=1)
            if self.use_reward:
                total = total + (self.gamma ** self.horizon) * survival * v_term
            return total, survival

        discount = torch.ones(batch, device=device, dtype=torch.float32)
        survival = torch.ones(batch, device=device, dtype=torch.float32)
        total = torch.zeros(batch, device=device, dtype=torch.float32)
        for step in range(self.horizon):
            action = candidates[:, step]
            z_next = self.model.predict_next(z, action)
            c_prob = torch.sigmoid(heads.predict_continuation_logit(z_next)).float()
            if self.use_reward:
                r_hat = heads.predict_reward(z_next, action).float()
            else:
                r_hat = torch.zeros(batch, device=device, dtype=torch.float32)
            total = total + discount * (r_hat + effective_survival_bonus * c_prob)
            survival = survival * c_prob
            discount = discount * self.gamma * c_prob
            z = z_next

        if self.use_reward:
            v_term = heads.predict_value(z).float()
            total = total + discount * v_term
        return total, survival

    @torch.inference_mode()
    def plan(self, frame_stack: torch.Tensor) -> PlanResult:
        """Plan the best action for a single observation frame stack of shape (4, H, W) or (1, 4, H, W)."""
        if frame_stack.ndim == 3:
            frame_stack = frame_stack.unsqueeze(0)
        device = next(self.model.parameters()).device
        if frame_stack.dtype == torch.uint8:
            obs = frame_stack.to(device=device, dtype=torch.float32).div_(255.0)
        elif frame_stack.device.type == 'cpu':
            obs = frame_stack.to(dtype=torch.float32)
            if obs.max().item() > 1.5:
                obs = obs / 255.0
            obs = obs.to(device=device)
        else:
            obs = frame_stack.to(device=device, dtype=torch.float32)
            scale = torch.where(obs.max() > 1.5, 255.0, 1.0)
            obs = obs / scale

        z0 = self.model.encode(obs)
        probs = self._initial_probs(device)

        best_score = torch.tensor(float('-inf'), device=device, dtype=torch.float32)
        best_action = torch.zeros((), device=device, dtype=torch.long)
        best_survival = torch.ones((), device=device, dtype=torch.float32)

        for iteration in range(self.iterations):
            candidates = self._sample_candidates(probs, iteration)
            scores, survivals = self._evaluate_candidates(z0, candidates)

            top_idx = torch.argmax(scores)
            top_score = scores[top_idx]
            improved = top_score > best_score
            best_score = torch.where(improved, top_score, best_score)
            best_action = torch.where(improved, candidates[top_idx, 0], best_action)
            best_survival = torch.where(improved, survivals[top_idx], best_survival)

            elites = candidates[torch.topk(scores, self.num_elites).indices]  # (E, H)
            one_hot = torch.nn.functional.one_hot(elites, self.num_actions).float()
            empirical = one_hot.mean(dim=0)  # (H, A)
            probs = (1.0 - self.momentum) * probs + self.momentum * empirical
            probs = probs.clamp_min(self.min_prob)
            probs = probs / probs.sum(dim=-1, keepdim=True)

        self._prev_probs = probs.detach()
        summary = torch.cat((
            best_score.reshape(1),
            best_action.to(torch.float32).reshape(1),
            best_survival.reshape(1),
            probs[0].detach().float(),
        )).cpu().numpy()
        return PlanResult(
            action=int(summary[1]),
            expected_return=float(summary[0]),
            survival_prob=float(summary[2]),
            action_probs=summary[3:].astype(np.float32, copy=True),
        )
