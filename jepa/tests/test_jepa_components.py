"""Focused unit tests for every vital JEPA module and the latent CEM planner."""
import unittest
import numpy as np
import torch

from jepa.model import (
    ActionConditionedJEPA,
    ActionDynamicsPredictor,
    CategoricalCEMPlanner,
    PatchViTEncoder,
    SpatialJEPAPredictor,
    build_2d_sincos_pos_embed,
    ema_decay_schedule,
    patch_vicreg_loss,
    sample_block_masks,
)
from jepa.pixels import make_rollout_env
from jepa.play import FrameStackBuffer, evaluate_episode


class _StubHeads:
    def __init__(self, target_action: int, survival_action: int):
        self.target_action = target_action
        self.survival_action = survival_action

    def predict_reward(self, z_next: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return torch.where(action == self.target_action, torch.full_like(action, 5.0, dtype=torch.float32),
                           torch.full_like(action, -1.0, dtype=torch.float32))

    def predict_continuation_logit(self, z_next: torch.Tensor) -> torch.Tensor:
        # Encode survival preference inside z_next[:, 0, 0]
        return z_next[:, 0, 0]

    def predict_value(self, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)


class _StubJEPAModel(torch.nn.Module):
    """Controlled world model stub to verify CEM planner optimization directly."""

    def __init__(self, target_action: int = 7, survival_action: int = 3):
        super().__init__()
        self.num_actions = 10
        self.survival_action = survival_action
        self._dummy = torch.nn.Parameter(torch.zeros(1))
        self.heads = _StubHeads(target_action, survival_action)

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.zeros((frames.shape[0], 4, 8), device=frames.device, dtype=torch.float32)

    def predict_next(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(z)
        out[:, 0, 0] = torch.where(action == self.survival_action, 6.0, -6.0)
        return out


class JEPAComponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_2d_sincos_pos_embed_shape_uniqueness_and_validation(self):
        pos = build_2d_sincos_pos_embed(4, 4, 16)
        self.assertEqual(pos.shape, (1, 16, 16))
        self.assertTrue(torch.isfinite(pos).all())
        # Distinct spatial locations must not collide.
        for i in range(16):
            for j in range(i + 1, 16):
                self.assertGreater((pos[0, i] - pos[0, j]).abs().sum().item(), 1e-3)
        with self.assertRaises(ValueError):
            build_2d_sincos_pos_embed(4, 4, 10)

    def test_block_masking_disjoint_complete_and_deterministic(self):
        gen1 = torch.Generator().manual_seed(42)
        gen2 = torch.Generator().manual_seed(42)
        m1 = sample_block_masks(5, 8, 8, mask_ratio=0.5, num_blocks=4, generator=gen1)
        m2 = sample_block_masks(5, 8, 8, mask_ratio=0.5, num_blocks=4, generator=gen2)
        self.assertTrue(torch.equal(m1.context_indices, m2.context_indices))
        self.assertTrue(torch.equal(m1.target_indices, m2.target_indices))
        self.assertEqual(m1.context_indices.shape, (5, 32))
        self.assertEqual(m1.target_indices.shape, (5, 32))
        full = set(range(64))
        for b in range(5):
            ctx = set(m1.context_indices[b].tolist())
            tgt = set(m1.target_indices[b].tolist())
            self.assertEqual(len(ctx), 32)
            self.assertEqual(len(tgt), 32)
            self.assertFalse(ctx & tgt)
            self.assertEqual(ctx | tgt, full)

        for bad in (dict(mask_ratio=0.0), dict(mask_ratio=1.0), dict(num_blocks=0)):
            with self.assertRaises(ValueError):
                sample_block_masks(2, 4, 4, **bad)

    def test_patch_vit_encoder_sizes_and_zero_masked_pixel_leakage(self):
        with torch.no_grad():
            for img_size, patch_size in ((64, 16), (84, 12), (128, 16), (192, 16), (256, 16)):
                enc = PatchViTEncoder(img_size=img_size, patch_size=patch_size, embed_dim=16, depth=1, num_heads=2)
                out = enc(torch.zeros(2, 4, img_size, img_size))
                grid = img_size // patch_size
                self.assertEqual(out.shape, (2, grid * grid, 16))

            # Context encoder must be completely invariant to pixels inside masked-out patches.
            enc = PatchViTEncoder(img_size=64, patch_size=16, embed_dim=16, depth=2, num_heads=2).eval()
            x = torch.rand(2, 4, 64, 64)
            # Patch 0 is top-left [0:16, 0:16]; patch 15 is bottom-right [48:64, 48:64].
            ctx_idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
            y1 = enc(x, patch_indices=ctx_idx)
            x_corrupted = x.clone()
            x_corrupted[:, :, 16:, :] = 99.0  # Corrupt rows outside patches 0..3.
            y2 = enc(x_corrupted, patch_indices=ctx_idx)
            torch.testing.assert_close(y1, y2)

    def test_spatial_and_action_dynamics_predictors(self):
        spatial = SpatialJEPAPredictor(grid_size=4, embed_dim=16, predictor_dim=16, depth=2, num_heads=2)
        ctx = torch.randn(3, 8, 16)
        ctx_idx = torch.arange(8).unsqueeze(0).expand(3, -1)
        tgt_idx = torch.arange(8, 16).unsqueeze(0).expand(3, -1)
        pred = spatial(ctx, ctx_idx, tgt_idx)
        self.assertEqual(pred.shape, (3, 8, 16))

        dyn = ActionDynamicsPredictor(grid_size=4, embed_dim=16, predictor_dim=16, depth=2, num_heads=2)
        z = torch.randn(3, 16, 16)
        next_a0 = dyn(z, torch.zeros(3, dtype=torch.long))
        next_a5 = dyn(z, torch.full((3,), 5, dtype=torch.long))
        self.assertEqual(next_a0.shape, z.shape)
        self.assertGreater((next_a0 - next_a5).abs().sum().item(), 1e-5)

    def test_patch_vicreg_catches_static_spatial_collapse(self):
        # Identical across batch (even with huge spatial variation across patches!) must be penalized.
        static_template = torch.randn(1, 16, 16).expand(12, -1, -1)
        collapsed_var, _, _ = patch_vicreg_loss(static_template, std_target=1.0)
        diverse_var, _, _ = patch_vicreg_loss(torch.randn(64, 16, 16) * 1.5, std_target=1.0)
        self.assertGreater(collapsed_var.item(), 0.9)
        self.assertLess(diverse_var.item(), 0.05)

    def test_ema_cosine_schedule(self):
        start = ema_decay_schedule(0, 100, 0.99, 0.999)
        mid = ema_decay_schedule(50, 100, 0.99, 0.999)
        end = ema_decay_schedule(99, 100, 0.99, 0.999)
        self.assertAlmostEqual(start, 0.99, places=6)
        self.assertAlmostEqual(end, 0.999, places=6)
        self.assertTrue(start < mid < end)
        self.assertEqual(ema_decay_schedule(10, 100, 0.99, 0.99), 0.99)

    def test_full_jepa_gradients_detachment_and_target_isolation(self):
        torch.manual_seed(0)
        model = ActionConditionedJEPA(
            latent_dim=16, img_size=64, patch_size=16, encoder_depth=2, encoder_heads=2,
            hidden_width=16, blocks=2, spatial_blocks=1, predictor_heads=2,
        )
        frames = torch.rand(3, 4, 4, 64, 64)
        actions = torch.tensor([[0, 1, 2], [4, 5, 6], [7, 8, 9]])
        mask = torch.ones(3, 3)
        rewards = torch.tensor([[0.1, 0.5, -1.0], [0.0, 0.2, 0.3], [1.0, 0.0, 0.0]])
        terminals = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        returns = torch.randn(3, 4)

        gen = torch.Generator().manual_seed(7)
        loss, metrics = model.objective(
            frames, actions, mask,
            rewards=rewards, terminals=terminals, returns=returns, has_rewards=True,
            mask_generator=gen,
        )
        loss.backward()

        # Every trainable branch gets non-zero gradients on step 1; EMA target gets none.
        for name, module in (
            ('encoder', model.encoder),
            ('spatial_predictor', model.spatial_predictor),
            ('dynamics', model.dynamics),
            ('action_embed', model.dynamics.action_embed),
            ('heads', model.heads),
        ):
            grad_sum = sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
            self.assertGreater(grad_sum, 0.0, f'{name} received zero gradient')
        self.assertTrue(all(p.grad is None for p in model.target_encoder.parameters()))
        self.assertGreater(metrics['spatial_mse'], 0.0)
        self.assertGreater(metrics['reward_loss'], 0.0)
        self.assertGreater(metrics['continuation_loss'], 0.0)
        self.assertGreater(metrics['value_loss'], 0.0)

        # Verify task heads are detached from encoder/dynamics when detach_task_heads=True.
        enc_grads_1 = [p.grad.clone() for p in model.encoder.parameters()]
        dyn_grads_1 = [p.grad.clone() for p in model.dynamics.parameters()]
        model.zero_grad()
        gen2 = torch.Generator().manual_seed(7)
        loss2, _ = model.objective(
            frames, actions, mask,
            rewards=rewards * 100.0 + 50.0, terminals=1.0 - terminals, returns=returns * -10.0,
            has_rewards=True, detach_task_heads=True, mask_generator=gen2,
        )
        loss2.backward()
        for g1, p in zip(enc_grads_1, model.encoder.parameters()):
            torch.testing.assert_close(g1, p.grad)
        for g1, p in zip(dyn_grads_1, model.dynamics.parameters()):
            torch.testing.assert_close(g1, p.grad)

    def test_cem_planner_selects_optimal_reward_and_survival_actions(self):
        stub = _StubJEPAModel(target_action=7, survival_action=3)
        obs = torch.zeros(4, 64, 64)

        reward_planner = CategoricalCEMPlanner(
            stub, horizon=4, num_samples=32, num_elites=8, iterations=3, use_reward=True, seed=0
        )
        res = reward_planner.plan(obs)
        self.assertEqual(res.action, 7)
        self.assertEqual(res.action_probs.shape, (10,))
        self.assertAlmostEqual(float(res.action_probs.sum()), 1.0, places=5)
        self.assertGreater(res.expected_return, 0.0)

        survival_planner = CategoricalCEMPlanner(
            stub, horizon=4, num_samples=32, num_elites=8, iterations=3, use_reward=False, seed=0
        )
        s_res = survival_planner.plan(obs)
        self.assertEqual(s_res.action, 3)
        self.assertGreater(s_res.survival_prob, 0.9)

    def test_frame_stack_buffer_and_headless_episode_rollout(self):
        buf = FrameStackBuffer(resolution=64)
        f0 = np.full((64, 64), 10, dtype=np.uint8)
        f1 = np.full((64, 64), 20, dtype=np.uint8)
        s0 = buf.reset(f0)
        self.assertEqual(tuple(s0.shape), (4, 64, 64))
        for k in range(4):
            self.assertAlmostEqual(float(s0[k].mean().item()), 10 / 255.0, places=5)
        s1 = buf.push(f1)
        self.assertAlmostEqual(float(s1[0].mean().item()), 10 / 255.0, places=5)
        self.assertAlmostEqual(float(s1[3].mean().item()), 20 / 255.0, places=5)

        model = ActionConditionedJEPA(
            latent_dim=16, img_size=64, patch_size=16, encoder_depth=1, encoder_heads=2,
            hidden_width=16, blocks=1, spatial_blocks=1, predictor_heads=2,
        ).eval()
        planner = CategoricalCEMPlanner(
            model, horizon=3, num_samples=16, num_elites=4, iterations=2, use_reward=True, seed=0
        )
        env = make_rollout_env()
        try:
            summary = evaluate_episode(env, planner, resolution=64, seed=0, max_steps=3)
            self.assertEqual(summary['steps'], 3)
            for key in ('score', 'arcade_score', 'segments_destroyed', 'total_reward',
                        'avg_expected_return', 'avg_survival_prob'):
                self.assertIn(key, summary)
        finally:
            env.close()


if __name__ == '__main__':
    unittest.main()
