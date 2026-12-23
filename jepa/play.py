"""Play and evaluate Centipede using a trained Action-Conditioned JEPA + CEM planner."""
from __future__ import annotations

from collections import deque
import os
from pathlib import Path
import time
import numpy as np
import torch

from jepa.config import validate
from jepa.model import CategoricalCEMPlanner, FRAME_STACK, PlanResult
from jepa.pixels import capture_frame, make_rollout_env
from jepa.runtime import Cancellation, device_for, emit
from jepa.train import autocast_context, load_model, resolve_amp_dtype

ACTION_LABELS = (
    'NOOP', 'LEFT', 'RIGHT', 'UP', 'DOWN',
    'L+F', 'R+F', 'U+F', 'D+F', 'FIRE',
)


class FrameStackBuffer:
    """Maintains a 4-frame grayscale stack matching SequenceDataset's reset semantics."""

    def __init__(self, resolution: int, stack_size: int = FRAME_STACK) -> None:
        self.resolution = resolution
        self.stack_size = stack_size
        self._frames: deque[np.ndarray] = deque(maxlen=stack_size)

    def reset(self, frame: np.ndarray) -> torch.Tensor:
        self._frames.clear()
        for _ in range(self.stack_size):
            self._frames.append(frame)
        return self.tensor()

    def push(self, frame: np.ndarray) -> torch.Tensor:
        self._frames.append(frame)
        return self.tensor()

    def tensor(self) -> torch.Tensor:
        stacked = np.stack(list(self._frames), axis=0)
        return torch.from_numpy(stacked).float() / 255.0


def resolve_jepa_checkpoint(c: dict) -> Path:
    explicit = c.get('play_checkpoint', '').strip()
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise FileNotFoundError(f'JEPA checkpoint not found: {path}')
        return path
    output = Path(c['dynamics_output'])
    for name in ('best.pt', 'final.pt', 'current.pt', 'cancelled.pt'):
        candidate = output / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f'No JEPA checkpoint found in {output}. Train a model first or pass --play-checkpoint.'
    )


def evaluate_episode(
    env,
    planner: CategoricalCEMPlanner,
    resolution: int,
    *,
    seed: int | None = None,
    max_steps: int = 10000,
    on_step=None,
    cancel: Cancellation | None = None,
    amp_dtype: torch.dtype | None = None,
) -> dict:
    """Play a single Centipede episode with the JEPA planner and return episode stats."""
    planner.reset()
    env.reset(seed=seed)
    buffer = FrameStackBuffer(resolution)
    stack = buffer.reset(capture_frame(env, resolution))
    plan_device = next(planner.model.parameters()).device

    total_reward = 0.0
    steps = 0
    expected_returns = []
    survivals = []
    info = {}

    for _ in range(max_steps):
        if cancel is not None and cancel.cancelled:
            break
        with autocast_context(plan_device, amp_dtype):
            plan: PlanResult = planner.plan(stack)
        _, reward, terminated, truncated, info = env.step(plan.action)
        total_reward += float(reward)
        steps += 1
        expected_returns.append(plan.expected_return)
        survivals.append(plan.survival_prob)
        frame = capture_frame(env, resolution)
        stack = buffer.push(frame)
        if on_step is not None and not on_step(env, plan, info, steps):
            break
        if terminated or truncated:
            break

    return {
        'score': int(info.get('score', 0)),
        'arcade_score': int(info.get('arcade_score', 0)),
        'segments_destroyed': int(info.get('segments_destroyed', 0)),
        'spiders_destroyed': int(info.get('spiders_destroyed', 0)),
        'total_reward': float(total_reward),
        'steps': steps,
        'avg_expected_return': float(np.mean(expected_returns)) if expected_returns else 0.0,
        'avg_survival_prob': float(np.mean(survivals)) if survivals else 1.0,
    }


def _make_visual_callback(fps: int):
    import pygame

    pygame.init()
    game_w, game_h = 480, 496
    hud_w = 240
    screen = pygame.display.set_mode((game_w + hud_w, game_h))
    pygame.display.set_caption('JEPA Centipede — Latent CEM Planner')
    clock = pygame.time.Clock()
    font = pygame.font.SysFont('monospace', 14)
    title_font = pygame.font.SysFont('monospace', 16, bold=True)

    def on_step(env, plan: PlanResult, info: dict, steps: int) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key in (pygame.K_ESCAPE, pygame.K_q):
                return False

        rgb = env.render()
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        screen.fill((18, 20, 26))
        screen.blit(surf, (0, 0))

        x0 = game_w + 14
        y = 14
        screen.blit(title_font.render('JEPA CEM Planner', True, (240, 244, 248)), (x0, y))
        y += 28
        stats = [
            f"Score:    {info.get('arcade_score', info.get('score', 0))}",
            f"Lives:    {info.get('lives', '-')}",
            f"Segments: {info.get('segments_destroyed', 0)}",
            f"Steps:    {steps}",
            f"Action:   {ACTION_LABELS[plan.action]}",
            f"Pred Ret: {plan.expected_return:+.3f}",
            f"Alive P:  {plan.survival_prob:.3f}",
        ]
        for line in stats:
            screen.blit(font.render(line, True, (205, 214, 224)), (x0, y))
            y += 20

        y += 14
        screen.blit(title_font.render('Action probs', True, (240, 244, 248)), (x0, y))
        y += 24
        bar_max_w = hud_w - 86
        for idx, (label, prob) in enumerate(zip(ACTION_LABELS, plan.action_probs)):
            color = (72, 187, 120) if idx == plan.action else (96, 165, 250)
            screen.blit(font.render(f'{label:<5}', True, (200, 208, 218)), (x0, y))
            pygame.draw.rect(screen, (40, 46, 58), (x0 + 52, y + 3, bar_max_w, 12))
            pygame.draw.rect(screen, color, (x0 + 52, y + 3, max(1, int(bar_max_w * float(prob))), 12))
            y += 20

        pygame.display.flip()
        clock.tick(fps)
        return True

    def close() -> None:
        pygame.quit()

    return on_step, close


def play(c: dict, *, headless: bool = False) -> list[dict]:
    """Load a trained JEPA checkpoint and play Centipede via latent-space CEM planning."""
    validate(c, 'play')
    if headless:
        os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
        os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    cancel = Cancellation()
    device = device_for(c['device'])
    amp_dtype = resolve_amp_dtype(device, c['precision'])
    resolved_precision = 'bf16' if amp_dtype == torch.bfloat16 else 'fp32'
    emit('device', device=str(device), precision=resolved_precision, compiled=bool(c['compile']))

    ck_path = resolve_jepa_checkpoint(c)
    model, ck = load_model(ck_path, device)
    if c['compile']:
        if device.type == 'mps':
            emit('log', text='torch.compile is skipped on MPS due to Metal inductor limitations; running eager.')
        else:
            model.compile_submodules()
            emit('log', text='Compiled JEPA submodules with torch.compile.')
    has_rewards = bool(ck.get('has_rewards', False))
    resolution = int(ck['preprocessing']['resolution'])
    if not has_rewards:
        emit(
            'log',
            text='Checkpoint was trained without reward labels; planning for survival probability only. '
                 'Recollect data with the updated collector to enable reward/value-guided play.',
        )

    planner = CategoricalCEMPlanner(
        model,
        horizon=c['plan_horizon'],
        num_samples=c['plan_samples'],
        num_elites=c['plan_elites'],
        iterations=c['plan_iters'],
        use_reward=has_rewards,
        seed=c['seed'],
    )

    on_step, close_display = (None, lambda: None) if headless else _make_visual_callback(c['play_fps'])
    env = make_rollout_env()
    results = []
    start = time.monotonic()
    emit('start', phase='play', total=c['play_episodes'], checkpoint=str(ck_path), has_rewards=has_rewards)

    try:
        for episode in range(c['play_episodes']):
            if cancel.cancelled:
                break
            summary = evaluate_episode(
                env,
                planner,
                resolution,
                seed=c['seed'] + episode,
                max_steps=c['episode_limit'],
                on_step=on_step,
                cancel=cancel,
                amp_dtype=amp_dtype,
            )
            summary['episode'] = episode + 1
            results.append(summary)
            emit('episode', **summary)
    finally:
        env.close()
        close_display()

    mean_score = float(np.mean([r['arcade_score'] for r in results])) if results else 0.0
    mean_steps = float(np.mean([r['steps'] for r in results])) if results else 0.0
    emit(
        'done',
        phase='play',
        cancelled=cancel.cancelled,
        episodes=len(results),
        mean_arcade_score=mean_score,
        mean_steps=mean_steps,
        elapsed=time.monotonic() - start,
    )
    return results
